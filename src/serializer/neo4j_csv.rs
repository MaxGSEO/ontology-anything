//! CSV for `neo4j-admin database import full`: a nodes file (`id:ID`, `:LABEL`, typed
//! property columns) and a relationships file (`:START_ID`, `:END_ID`, `:TYPE`, typed
//! property columns). Ids are document-independent ([`crate::ir::stable_id_map`]), so
//! files from many documents can be imported side by side. Lists use neo4j's default
//! `;` array delimiter with `string[]` headers; the run's meta goes to `meta.json`.
//! Every row carries its lineage: `source_blake3`, `strategy`, `models`, `accepted_by`.
//! `evidence` and `locator` hold a fact's first quote and place; the last two columns,
//! `locators` and `evidences`, hold every distinct one as a JSON list
//! (`["page 3","page 9"]`), so a fact merged from several pages keeps them all.
//!
//! `schema.ogs.json` holds the schema as a Neo4j Ontology Graph Specification 3.0.0
//! model ([`crate::schema::ogs`]): labels, relationship types, property types and the
//! constraints Neo4j can create from them.
//!
//! Import with:
//! `neo4j-admin database import full --nodes=nodes.csv --relationships=relationships.csv --multiline-fields=true neo4j`

use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use tracing::debug;

use super::stream::TextOut;
use super::{fact_evidences, fact_locators, json_list, value_text};
use crate::ir::{stable_id_map, stable_relation_id, FactLineage, OntologyIR, Provenance};

pub const NODES_FILE: &str = "nodes.csv";
pub const RELATIONSHIPS_FILE: &str = "relationships.csv";
pub const META_FILE: &str = "meta.json";
pub const OGS_FILE: &str = crate::schema::ogs::FILE;

/// The files of a neo4j export.
pub struct Neo4jFiles {
    pub nodes: String,
    pub relationships: String,
    pub meta: String,
    /// The schema as a Neo4j OGS model.
    pub ogs: String,
}

/// The column type a property gets, from every value it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Long,
    Double,
    Boolean,
    Text,
    TextList,
}

impl Kind {
    fn of(v: &Value) -> Option<Kind> {
        Some(match v {
            Value::Null => return None,
            Value::Bool(_) => Kind::Boolean,
            Value::Number(n) if n.is_i64() || n.is_u64() => Kind::Long,
            Value::Number(_) => Kind::Double,
            Value::Array(_) => Kind::TextList,
            _ => Kind::Text,
        })
    }

    /// The kind every value fits: integers widen to doubles, anything mixed is text.
    pub(crate) fn infer<'a>(values: impl Iterator<Item = &'a Value>) -> Kind {
        let mut k: Option<Kind> = None;
        for v in values {
            let Some(x) = Kind::of(v) else { continue };
            k = Some(match (k, x) {
                (None, x) => x,
                (Some(a), b) if a == b => a,
                (Some(Kind::Long), Kind::Double) | (Some(Kind::Double), Kind::Long) => Kind::Double,
                _ => Kind::Text,
            });
        }
        k.unwrap_or(Kind::Text)
    }

    fn header_suffix(self) -> &'static str {
        match self {
            Kind::Long => ":long",
            Kind::Double => ":double",
            Kind::Boolean => ":boolean",
            Kind::Text => "",
            Kind::TextList => ":string[]",
        }
    }
}

/// One CSV field: quoted when it holds a delimiter, quote, line break or edge spaces.
/// An empty unquoted field is "no value" for neo4j.
fn field(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    if s.contains([',', '"', '\n', '\r'])
        || s.starts_with(char::is_whitespace)
        || s.ends_with(char::is_whitespace)
    {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// A property cell in its column's kind. List items cannot hold the `;` delimiter.
fn cell(v: Option<&Value>, kind: Kind) -> String {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return String::new();
    };
    let text = match (kind, v) {
        (Kind::TextList, Value::Array(a)) => a
            .iter()
            .filter(|x| !x.is_null())
            .map(|x| value_text(x).replace(';', ","))
            .collect::<Vec<_>>()
            .join(";"),
        (Kind::TextList, other) => value_text(other).replace(';', ","),
        (_, other) => value_text(other),
    };
    field(&text)
}

fn line(out: &mut String, cells: &[String]) {
    out.push_str(&cells.join(","));
    out.push('\n');
}

/// Column name that does not clash with the fixed ones.
fn column(name: &str, reserved: &[&str]) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if matches!(c, ':' | ',' | '"' | '\n' | '\r') {
                '_'
            } else {
                c
            }
        })
        .collect();
    if reserved.contains(&clean.as_str()) {
        format!("prop_{clean}")
    } else {
        clean
    }
}

fn evidence(prov: &[Provenance]) -> Option<&str> {
    prov.iter()
        .filter(|p| p.verified != Some(false))
        .find_map(|p| p.evidence.as_deref())
}

const NODE_FIXED: &[&str] = &[
    "id",
    "aliases",
    "confidence",
    "evidence",
    "locator",
    "locators",
    "evidences",
    "source_blake3",
    "strategy",
    "models",
    "accepted_by",
];
const REL_FIXED: &[&str] = &[
    "id",
    "confidence",
    "evidence",
    "locator",
    "locators",
    "evidences",
    "source_blake3",
    "strategy",
    "models",
    "accepted_by",
];
/// Lineage column headers, on nodes and relationships alike.
const LINEAGE_HEADER: [&str; 4] = [
    "source_blake3",
    "strategy",
    "models:string[]",
    "accepted_by",
];

/// Headers of the last two columns of both files.
const PROVENANCE_HEADER: [&str; 2] = ["locators", "evidences"];

/// `locators` and `evidences` cells: every distinct place and quote as a JSON list, and
/// how many of each were written.
fn provenance_cells(prov: &[Provenance], written: &mut (usize, usize)) -> [String; 2] {
    let locators = fact_locators(prov);
    let evidences = fact_evidences(prov);
    written.0 += locators.len();
    written.1 += evidences.len();
    let list = |n: usize, text: String| if n == 0 { String::new() } else { field(&text) };
    [
        list(locators.len(), json_list(&locators)),
        list(evidences.len(), json_list(&evidences)),
    ]
}

fn lineage_cells(l: Option<&FactLineage>) -> [String; 4] {
    match l {
        None => Default::default(),
        Some(l) => [
            field(&l.source_blake3),
            field(&l.strategy),
            cell(
                Some(&Value::Array(
                    l.models.iter().cloned().map(Value::String).collect(),
                )),
                Kind::TextList,
            ),
            field(&l.accepted_by),
        ],
    }
}

pub fn serialize(ir: &OntologyIR) -> Neo4jFiles {
    let mut files = Collect::default();
    // Writing into strings cannot fail.
    let _ = write(ir.clone(), &mut files);
    let mut take = |name: &str| {
        files
            .0
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, t)| std::mem::take(t))
            .unwrap_or_default()
    };
    Neo4jFiles {
        nodes: take(NODES_FILE),
        relationships: take(RELATIONSHIPS_FILE),
        meta: take(META_FILE),
        ogs: take(OGS_FILE),
    }
}

/// Where the files go: each is opened by name and written through a [`TextOut`].
pub(crate) trait FileSink {
    fn file(
        &mut self,
        name: &str,
        body: &mut dyn FnMut(&mut TextOut<'_>) -> std::io::Result<()>,
    ) -> std::io::Result<()>;
}

/// The files as strings, for [`serialize`].
#[derive(Default)]
struct Collect(Vec<(String, String)>);

impl FileSink for Collect {
    fn file(
        &mut self,
        name: &str,
        body: &mut dyn FnMut(&mut TextOut<'_>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let mut bytes = Vec::new();
        let mut out = TextOut::new(&mut bytes, false);
        body(&mut out)?;
        out.finish()?;
        self.0.push((
            name.to_string(),
            String::from_utf8(bytes).unwrap_or_default(),
        ));
        Ok(())
    }
}

/// The files as the members of the envelope's `files` object: `"name":"text"`, the text
/// JSON-escaped as it is written.
pub(crate) struct EnvelopeFiles<'a> {
    pub(crate) out: &'a mut dyn std::io::Write,
    pub(crate) first: bool,
}

impl FileSink for EnvelopeFiles<'_> {
    fn file(
        &mut self,
        name: &str,
        body: &mut dyn FnMut(&mut TextOut<'_>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        if !std::mem::take(&mut self.first) {
            self.out.write_all(b",")?;
        }
        serde_json::to_writer(&mut *self.out, name).map_err(std::io::Error::other)?;
        self.out.write_all(b":\"")?;
        let mut out = TextOut::new(&mut *self.out, true);
        body(&mut out)?;
        out.finish()?;
        self.out.write_all(b"\"")
    }
}

/// The files written into a folder, which is created when missing.
pub(crate) struct DirFiles<'a> {
    pub(crate) dir: &'a std::path::Path,
}

impl FileSink for DirFiles<'_> {
    fn file(
        &mut self,
        name: &str,
        body: &mut dyn FnMut(&mut TextOut<'_>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let path = self.dir.join(name);
        let named = |e: std::io::Error| {
            std::io::Error::new(e.kind(), format!("cannot write {}: {e}", path.display()))
        };
        std::fs::create_dir_all(self.dir).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("cannot create {}: {e}", self.dir.display()),
            )
        })?;
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path).map_err(named)?);
        let mut out = TextOut::new(&mut file, false);
        body(&mut out).map_err(named)?;
        out.finish().map_err(named)?;
        std::io::Write::flush(&mut file).map_err(named)
    }
}

/// Writes `meta.json`, `nodes.csv`, `relationships.csv` and `schema.ogs.json` (in that
/// order, the order of the envelope's `files`) into `files` while consuming `ir`: each
/// node and relationship row is written and its fact dropped before the next.
pub(crate) fn write(mut ir: OntologyIR, files: &mut dyn FileSink) -> std::io::Result<()> {
    files.file(META_FILE, &mut |out| {
        out.push_str(&serde_json::to_string_pretty(&ir.meta).unwrap_or_default());
        Ok(())
    })?;
    let ids = stable_id_map(&ir);

    // Nodes.
    let mut entities = std::mem::take(&mut ir.entities);
    let mut props: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for e in &entities {
        for (k, v) in &e.properties {
            props.entry(k.as_str()).or_default().push(v);
        }
    }
    let cols: Vec<(String, Kind)> = props
        .iter()
        .map(|(k, vs)| (k.to_string(), Kind::infer(vs.iter().copied())))
        .collect();
    drop(props);
    // (locators, evidence quotes) written, for the log.
    let mut kept = (0usize, 0usize);
    files.file(NODES_FILE, &mut |nodes| {
        let mut header = vec![
            "id:ID".to_string(),
            ":LABEL".to_string(),
            "aliases:string[]".to_string(),
            "confidence:float".to_string(),
            "evidence".to_string(),
            "locator".to_string(),
        ];
        header.extend(LINEAGE_HEADER.map(String::from));
        header.extend(cols.iter().map(|(k, kind)| {
            field(&format!(
                "{}{}",
                column(k, NODE_FIXED),
                kind.header_suffix()
            ))
        }));
        header.extend(PROVENANCE_HEADER.map(String::from));
        line(nodes, &header);
        let mut written: HashSet<&str> = HashSet::new();
        for e in std::mem::take(&mut entities) {
            let Some(id) = ids.get(&e.id) else { continue };
            if !written.insert(id.as_str()) {
                continue;
            }
            let mut row = vec![
                field(id),
                field(&e.entity_type.replace(';', "_")),
                cell(
                    Some(&Value::Array(
                        e.aliases.iter().cloned().map(Value::String).collect(),
                    )),
                    Kind::TextList,
                ),
                e.confidence.map(|c| c.to_string()).unwrap_or_default(),
                field(evidence(&e.provenance).unwrap_or("")),
                field(
                    &e.provenance
                        .first()
                        .map(|p| p.to_locator())
                        .unwrap_or_default(),
                ),
            ];
            row.extend(lineage_cells(e.lineage.as_deref()));
            row.extend(
                cols.iter()
                    .map(|(k, kind)| cell(e.properties.get(k), *kind)),
            );
            row.extend(provenance_cells(&e.provenance, &mut kept));
            line(nodes, &row);
            nodes.spill()?;
        }
        Ok(())
    })?;

    // Relationships whose two ends are nodes.
    let mut relations = std::mem::take(&mut ir.relations);
    let mut rprops: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for r in &relations {
        for (k, v) in &r.properties {
            rprops.entry(k.as_str()).or_default().push(v);
        }
    }
    let rcols: Vec<(String, Kind)> = rprops
        .iter()
        .map(|(k, vs)| (k.to_string(), Kind::infer(vs.iter().copied())))
        .collect();
    drop(rprops);
    let mut dangling = 0usize;
    files.file(RELATIONSHIPS_FILE, &mut |rels| {
        let mut header = vec![
            ":START_ID".to_string(),
            ":END_ID".to_string(),
            ":TYPE".to_string(),
            "id".to_string(),
            "confidence:float".to_string(),
            "evidence".to_string(),
            "locator".to_string(),
        ];
        header.extend(LINEAGE_HEADER.map(String::from));
        header.extend(
            rcols.iter().map(|(k, kind)| {
                field(&format!("{}{}", column(k, REL_FIXED), kind.header_suffix()))
            }),
        );
        header.extend(PROVENANCE_HEADER.map(String::from));
        line(rels, &header);
        for r in std::mem::take(&mut relations) {
            let (Some(s), Some(t)) = (ids.get(&r.source_id), ids.get(&r.target_id)) else {
                dangling += 1;
                continue;
            };
            let mut row = vec![
                field(s),
                field(t),
                field(&r.relation_type),
                field(&stable_relation_id(&r.relation_type, s, t)),
                r.confidence.map(|c| c.to_string()).unwrap_or_default(),
                field(evidence(&r.provenance).unwrap_or("")),
                field(
                    &r.provenance
                        .first()
                        .map(|p| p.to_locator())
                        .unwrap_or_default(),
                ),
            ];
            row.extend(lineage_cells(r.lineage.as_deref()));
            row.extend(
                rcols
                    .iter()
                    .map(|(k, kind)| cell(r.properties.get(k), *kind)),
            );
            row.extend(provenance_cells(&r.provenance, &mut kept));
            line(rels, &row);
            rels.spill()?;
        }
        Ok(())
    })?;
    if dangling > 0 {
        debug!(dangling, "neo4j_csv: relations with a missing end skipped");
    }
    files.file(OGS_FILE, &mut |out| {
        out.push_str(&crate::schema::ogs::to_ogs_json(
            &ir.schema,
            "ontology-anything",
            None,
        ));
        out.push('\n');
        Ok(())
    })?;
    debug!(
        format = "neo4j_csv",
        locators = kept.0,
        evidence = kept.1,
        "provenance written"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn quotes_fields_and_types_columns() {
        assert_eq!(field("a,b"), "\"a,b\"");
        assert_eq!(field("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(field("plain"), "plain");
        let (a, b, c) = (json!(1), json!(2.5), json!("x"));
        assert_eq!(Kind::infer([&a, &b].into_iter()), Kind::Double);
        assert_eq!(Kind::infer([&a, &c].into_iter()), Kind::Text);
        assert_eq!(
            cell(Some(&json!(["a;b", "c"])), Kind::TextList),
            "\"a,b;c\""
        );
    }
}
