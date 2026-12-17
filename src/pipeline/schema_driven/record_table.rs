//! Record tables: a table whose headers are the properties of one entity type becomes one
//! entity of that type per row, with no model call.
//!
//! * The **row type** is the entity type whose properties and keys match the most headers
//!   (at least two). A header matches after case, spacing and punctuation are folded and a
//!   unit in brackets is dropped (`Price (USD)` -> `price`).
//! * Values are coerced to the declared type and enums snapped to the schema's spelling.
//! * A header that names another entity type (`company`), or the object of a relation from
//!   the row type (`supplier` for `WITH_SUPPLIER`), becomes an entity of that type and a
//!   relation from the row entity.
//! * Total rows (`Total`, `Subtotal`, `Average`, `합계`, ...) and footnote rows (`※ ...`,
//!   `Note: ...`) are not entities ([`crate::schema::table_rows`]); a warning says which
//!   rows were left out.
//! * A pivot table (row labels down, periods across) is unpivoted when one entity type has
//!   a property for the row label, one for the column header and a number for the cell;
//!   otherwise it is left out with a warning.
//!
//! Every value is a verbatim cell, so every fact is grounded at its cell's char range.

use serde_json::{Map, Value};
use std::collections::HashMap;
use tracing::{debug, info, warn};

use super::{
    decimal_comma_column, declared_unit, fold, normalize_properties_in, parse_number, read_number,
    temporal_kind, ContextUnits, SchemaIndex,
};
use crate::ir::temporal::{self, DayMonthOrder};
use crate::ir::{Entity, HeldFact, HeldReason, Modality, Provenance, Relation};
use crate::pipeline::grounded_v2::structured::header_match::{
    self, exact_prop, strip_name_id_suffix, strip_unit, HeaderRole,
};
use crate::pipeline::grounded_v2::structured::{Cell, Table};
use crate::pipeline::grounded_v3::structured_ext;
use crate::preprocess::datafile::Columns;
use crate::schema::list_cells::{self, Separator};
use crate::schema::table_rows::{self, is_total_label, LeftOut, LeftOutRows, RowScan};
use crate::schema::units;
use crate::schema::{EntityTypeDef, OntologySchema, SchemaMode};

/// What the record tables of one text yield.
#[derive(Debug, Default)]
pub struct TableFacts {
    pub entities: Vec<Entity>,
    pub relations: Vec<Relation>,
    pub warnings: Vec<String>,
    /// Cell values the schema did not let in (a wrong type, an enum, range or pattern
    /// miss), each with its row as provenance.
    pub held: Vec<HeldFact>,
    /// Char ranges of the text that are not a mapped table (prose, unmapped tables), for
    /// the model.
    pub prose: Vec<(usize, usize)>,
    pub tables_mapped: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum Col {
    /// The row entity's name.
    Name,
    /// A declared property of the row entity.
    Prop(String),
    /// An entity of another type, linked to the row entity by `rel` (row entity is the
    /// source when the flag is true).
    Entity {
        ty: String,
        rel: Option<(String, bool)>,
    },
    /// A declared property of the referenced entity in column `owner_col` (wide row).
    EntityProp { owner_col: usize, prop: String },
    /// Nothing in the schema; kept as an undeclared property outside strict mode.
    Extra(String),
}

fn type_names(et: &EntityTypeDef) -> Vec<String> {
    std::iter::once(fold(&et.name))
        .chain(et.synonyms.iter().map(|s| fold(s)))
        .collect()
}

/// Resolves an unmapped column in a wide row to a declared property of one of the row's
/// referenced entity columns (either prefixed like `Supplier Country` -> `Company.country`,
/// or uniquely owned by one referenced entity type like `language` -> `Project.language`).
fn ref_entity_prop(
    schema: &OntologySchema,
    headers: &[String],
    cols: &[Col],
    col_idx: usize,
) -> Option<Col> {
    let h = &headers[col_idx];
    let hf = fold(strip_unit(h));
    if hf.is_empty() {
        return None;
    }
    // 1. Prefixed with a referenced entity column's header or type name/synonym.
    let mut prefixed: Vec<(usize, String)> = Vec::new();
    for (i, col) in cols.iter().enumerate() {
        let Col::Entity { ty, .. } = col else {
            continue;
        };
        let Some(et) = schema.entity_types.iter().find(|e| e.name == *ty) else {
            continue;
        };
        let col_f = fold(strip_unit(&headers[i]));
        let col_base = strip_name_id_suffix(&col_f);
        let mut prefixes: Vec<String> = vec![col_f.clone()];
        if col_base != col_f {
            prefixes.push(col_base.to_string());
        }
        for tn in type_names(et) {
            if !prefixes.contains(&tn) {
                prefixes.push(tn);
            }
        }
        // Prefer longer prefixes first to avoid accidental partial matches.
        prefixes.sort_by_key(|p| std::cmp::Reverse(p.len()));
        for prefix in &prefixes {
            if prefix.is_empty() || hf.len() <= prefix.len() {
                continue;
            }
            if let Some(rest) = hf.strip_prefix(prefix.as_str()) {
                if let Some(prop) = et
                    .properties
                    .keys()
                    .chain(et.keys.iter())
                    .find(|p| fold(p) == rest && p.as_str() != "name")
                {
                    prefixed.push((i, prop.clone()));
                    break;
                }
            }
        }
    }
    if prefixed.len() == 1 {
        let (owner_col, prop) = prefixed.into_iter().next().unwrap();
        return Some(Col::EntityProp { owner_col, prop });
    }
    // 2. Unprefixed property declared on exactly one referenced entity column's type.
    let mut unprefixed: Vec<(usize, String)> = Vec::new();
    for (i, col) in cols.iter().enumerate() {
        let Col::Entity { ty, .. } = col else {
            continue;
        };
        let Some(et) = schema.entity_types.iter().find(|e| e.name == *ty) else {
            continue;
        };
        if let Some(prop) = exact_prop(et, h) {
            if prop != "name" {
                unprefixed.push((i, prop));
            }
        }
    }
    if unprefixed.len() == 1 {
        let (owner_col, prop) = unprefixed.into_iter().next().unwrap();
        return Some(Col::EntityProp { owner_col, prop });
    }
    None
}

/// A table's row type, each column's role, and its unmatched-column warnings.
type ColumnPlan = (String, Vec<Col>, Vec<String>);

/// A table's row type, each column's role, and a warning per column that matches nothing
/// in the schema. The rules are [`header_match`]'s, shared with the grounded table route;
/// `None` when no entity type has at least two of the headers as properties or keys.
fn map_columns(
    schema: &OntologySchema,
    headers: &[String],
    rows: &[Vec<Option<Cell>>],
) -> Option<ColumnPlan> {
    let plan = header_match::plan(schema, headers, rows);
    let row_ty = plan.row_type.clone()?;
    let mut cols: Vec<Col> = headers
        .iter()
        .zip(&plan.columns)
        .map(|(h, role)| match role {
            Some(HeaderRole::Name(t)) if *t == row_ty => Col::Name,
            Some(HeaderRole::Prop(t, p)) if *t == row_ty => Col::Prop(p.clone()),
            Some(HeaderRole::Entity { ty, rel }) => Col::Entity {
                ty: ty.clone(),
                rel: rel.clone(),
            },
            _ => Col::Extra(snake(h)),
        })
        .collect();
    // Second pass: attach wide-row secondary columns to their referenced entity columns,
    // first those the plan gives another type's property (`dept_location`).
    for j in 0..cols.len() {
        if !matches!(cols[j], Col::Extra(_)) {
            continue;
        }
        if let Some(HeaderRole::Prop(t, p)) = &plan.columns[j] {
            let owners: Vec<usize> = cols
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c, Col::Entity { ty, .. } if ty == t))
                .map(|(i, _)| i)
                .collect();
            if let [owner_col] = owners.as_slice() {
                cols[j] = Col::EntityProp {
                    owner_col: *owner_col,
                    prop: p.clone(),
                };
                continue;
            }
        }
        if let Some(ep) = ref_entity_prop(schema, headers, &cols, j) {
            cols[j] = ep;
        }
    }
    let unmatched: Vec<usize> = cols
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c, Col::Extra(_)))
        .map(|(i, _)| i)
        .collect();
    let warnings = plan.warnings(headers, &unmatched);
    Some((row_ty, cols, warnings))
}

fn snake(h: &str) -> String {
    let mut out = String::new();
    for c in strip_unit(h).chars() {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    out.trim_end_matches('_').to_string()
}

/// The 1-based line of char `at` of the text.
fn line_of(chars: &[char], at: usize) -> usize {
    chars[..at.min(chars.len())]
        .iter()
        .filter(|c| **c == '\n')
        .count()
        + 1
}

fn cell_prov(c: &Cell) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.char_start = Some(c.char_start);
    p.char_end = Some(c.char_end);
    p.evidence = Some(c.value.clone());
    p.verified = Some(true);
    p
}

/// The values of a list cell as cells of their own, each at its place in the text.
fn piece_cells(chars: &[char], c: &Cell, sep: Separator) -> Vec<Cell> {
    let (s, e) = (c.char_start.min(chars.len()), c.char_end.min(chars.len()));
    let raw: String = chars[s..e].iter().collect();
    list_cells::locate(&c.value, &raw, sep)
        .into_iter()
        .map(|(text, a, b)| Cell {
            value: text.to_string(),
            char_start: s + a,
            char_end: s + b,
        })
        .collect()
}

/// Provenance over a row's span: the verbatim row text as evidence.
fn row_prov(text_chars: &[char], cells: &[&Cell]) -> Provenance {
    let s = cells.iter().map(|c| c.char_start).min().unwrap_or(0);
    let e = cells.iter().map(|c| c.char_end).max().unwrap_or(s);
    let mut p = Provenance::empty(Modality::Text);
    p.char_start = Some(s);
    p.char_end = Some(e);
    p.evidence = Some(
        text_chars[s.min(text_chars.len())..e.min(text_chars.len())]
            .iter()
            .collect(),
    );
    p.verified = Some(true);
    p
}

fn is_number(et: Option<&EntityTypeDef>, prop: &str) -> bool {
    et.and_then(|d| d.properties.get(prop)).is_some_and(|p| {
        matches!(
            p.prop_type.to_lowercase().as_str(),
            "number" | "float" | "integer" | "int"
        )
    })
}

/// How a column's cells are read before the declared type is applied.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum CellRead {
    #[default]
    Text,
    /// Numbers written with a decimal comma.
    DecimalComma,
    /// Dates (or date-times) whose day-month order the column proves.
    Temporal {
        datetime: bool,
        order: DayMonthOrder,
    },
}

/// The cell's text, its number when the column writes a decimal comma, or its ISO date
/// when the column proves a day-month order. A cell that does not read that way stays
/// text and the declared type decides (a date the calendar lacks is left out).
fn cell_value(c: &Cell, read: CellRead) -> Value {
    match read {
        // A unit beside the digits (`3,5 kg`) stays for the declared unit to read.
        CellRead::DecimalComma
            if units::read_measure(&c.value, true).is_some_and(|m| m.unit.is_some()) =>
        {
            Value::String(c.value.clone())
        }
        CellRead::DecimalComma => match read_number(&c.value, true) {
            Some((n, _)) => serde_json::json!(n),
            None => Value::String(c.value.clone()),
        },
        CellRead::Temporal { datetime, order } if order != DayMonthOrder::Unknown => {
            let raw = Value::String(c.value.clone());
            temporal::read_value(&raw, datetime, order)
                .map(Value::String)
                .unwrap_or(raw)
        }
        _ => Value::String(c.value.clone()),
    }
}

/// `date` or `datetime` when `prop` of `et` is declared as one.
fn temporal_of(et: Option<&EntityTypeDef>, prop: &str) -> Option<&'static str> {
    et.and_then(|d| d.properties.get(prop))
        .and_then(|p| temporal_kind(&p.prop_type))
}

struct Builder<'a> {
    idx: &'a SchemaIndex<'a>,
    mode: SchemaMode,
    out: TableFacts,
    next: usize,
}

impl Builder<'_> {
    fn entity(&mut self, ty: &str, raw: Map<String, Value>, prov: Provenance) -> String {
        self.entity_in(ty, raw, prov, &ContextUnits::new())
    }

    /// [`Self::entity`] with the units the columns' headers or the table's title give.
    fn entity_in(
        &mut self,
        ty: &str,
        raw: Map<String, Value>,
        prov: Provenance,
        context: &ContextUnits,
    ) -> String {
        let def = self.idx.entity_type(ty);
        let (props, rejects) = normalize_properties_in(
            self.idx,
            ty,
            def.map(|d| &d.properties),
            raw,
            self.mode,
            context,
        );
        let name = props
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_default();
        for r in rejects {
            self.out.held.push(HeldFact {
                kind: "property".into(),
                fact_type: ty.to_string(),
                name: name.clone(),
                reason: HeldReason::SchemaViolation,
                confidence: None,
                provenance: Some(prov.clone()),
                detail: Some(r.detail()),
                ends: Default::default(),
            });
        }
        let id = format!("t{}", self.next);
        self.next += 1;
        self.out.entities.push(Entity {
            typed_by_source: true,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: id.clone(),
            entity_type: ty.to_string(),
            properties: props,
            aliases: Vec::new(),
            provenance: vec![prov],
            confidence: Some(1.0),
        });
        id
    }

    /// An entity named by one cell: `name` and, when the type is keyed by one property,
    /// that key too.
    fn named(&mut self, ty: &str, c: &Cell) -> String {
        let mut raw = Map::new();
        raw.insert("name".into(), Value::String(c.value.clone()));
        if let Some(def) = self.idx.entity_type(ty) {
            if let [k] = def.keys.as_slice() {
                raw.insert(k.clone(), Value::String(c.value.clone()));
            }
        }
        self.entity(ty, raw, cell_prov(c))
    }

    fn relation(&mut self, rel: &str, src: String, dst: String, prov: Provenance) {
        let id = format!("tr{}", self.out.relations.len());
        self.out.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: rel.to_string(),
            source_id: src,
            target_id: dst,
            properties: Default::default(),
            provenance: vec![prov],
            confidence: Some(1.0),
        });
    }

    fn record_table(
        &mut self,
        name: &str,
        t: &Table,
        row_ty: &str,
        cols: &[Col],
        chars: &[char],
        title_unit: Option<&str>,
    ) {
        let def = self.idx.entity_type(row_ty);
        let keys: Vec<String> = def.map(|d| d.keys.clone()).unwrap_or_default();
        let (mut rows, mut totals, mut no_entity) = (0usize, 0usize, 0usize);
        // Columns of numbers written with a decimal comma, and date columns whose values
        // prove a day-month order (`13/02/2024` makes the column's `04/02/2024` 4 February).
        let reads: Vec<CellRead> = cols
            .iter()
            .enumerate()
            .map(|(i, col)| {
                let (owner, prop) = match col {
                    Col::Prop(p) => (def, p),
                    Col::EntityProp { owner_col, prop } => match &cols[*owner_col] {
                        Col::Entity { ty, .. } => (self.idx.entity_type(ty), prop),
                        _ => return CellRead::Text,
                    },
                    _ => return CellRead::Text,
                };
                let values = || {
                    t.rows
                        .iter()
                        .filter_map(move |r| r.get(i)?.as_ref())
                        .map(|c| c.value.as_str())
                };
                if let Some(kind) = temporal_of(owner, prop) {
                    let order = temporal::infer_day_month_order(values());
                    info!(column = %t.headers.get(i).map(String::as_str).unwrap_or(""), property = %prop, kind, order = order.as_str(), "date column read with its day-month order");
                    return CellRead::Temporal {
                        datetime: kind == "datetime",
                        order,
                    };
                }
                if is_number(owner, prop) && decimal_comma_column(values()) {
                    CellRead::DecimalComma
                } else {
                    CellRead::Text
                }
            })
            .collect();
        let left_out = RowScan::over(&t.rows);
        let footnote_unit = left_out.values().find_map(|l| match l {
            LeftOut::Footnote(text) => table_rows::stated_unit(text),
            LeftOut::Total => None,
        });
        let stated = title_unit.map(str::to_string).or(footnote_unit);
        // Per column: the unit its header names (`Weight (g)`), else the one the title or
        // a footnote states when it measures what the property declares.
        let col_units: Vec<Option<(&str, String)>> = cols
            .iter()
            .enumerate()
            .map(|(i, col)| {
                let (owner, prop) = match col {
                    Col::Prop(p) => (def, p),
                    Col::EntityProp { owner_col, prop } => match &cols[*owner_col] {
                        Col::Entity { ty, .. } => (self.idx.entity_type(ty), prop),
                        _ => return None,
                    },
                    _ => return None,
                };
                let declared = owner
                    .and_then(|d| d.properties.get(prop))
                    .and_then(declared_unit)?;
                let header = t.headers.get(i).map(String::as_str).unwrap_or("");
                let unit = units::header_unit(header)
                    .map(|u| u.symbol.to_string())
                    .or_else(|| {
                        let s = stated.as_deref()?;
                        units::lookup(s)
                            .filter(|u| u.dim == declared.dim)
                            .map(|_| s.to_string())
                    })?;
                info!(column = %header, property = %prop, unit = %unit, declared = declared.symbol, "column unit read from its header or the table title");
                Some((prop.as_str(), unit))
            })
            .collect();
        let row_context: ContextUnits = cols
            .iter()
            .zip(&col_units)
            .filter(|(c, _)| matches!(c, Col::Prop(_)))
            .filter_map(|(_, u)| u.as_ref().map(|(p, u)| (p.to_string(), u.clone())))
            .collect();
        let lists = self.list_columns(t, cols, &left_out);
        let mut list_cells_split = vec![0usize; cols.len()];
        let mut left = LeftOutRows::default();
        for (k, row) in t.rows.iter().enumerate() {
            let cell = |i: usize| row.get(i).and_then(Option::as_ref);
            if let Some(why) = left_out.get(&k) {
                let cells: Vec<&Cell> = row.iter().flatten().collect();
                let place = cells
                    .first()
                    .map(|c| format!("line {}", line_of(chars, c.char_start)))
                    .unwrap_or_default();
                match why {
                    LeftOut::Total => {
                        totals += 1;
                        left.totals.push(place);
                    }
                    LeftOut::Footnote(_) => {
                        let text = row_prov(chars, &cells).evidence.unwrap_or_default();
                        left.footnotes.push((place, text));
                    }
                }
                continue;
            }
            let name_cell = cols.iter().position(|c| *c == Col::Name).and_then(cell);
            let key_cells: Vec<&Cell> = cols
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c, Col::Prop(p) if keys.contains(p)))
                .filter_map(|(i, _)| cell(i))
                .collect();
            let mut raw = Map::new();
            let mut used: Vec<&Cell> = Vec::new();
            for (i, col) in cols.iter().enumerate() {
                let Some(c) = cell(i) else { continue };
                match col {
                    Col::Name => {
                        raw.insert("name".into(), Value::String(c.value.clone()));
                    }
                    Col::Prop(p) => {
                        raw.insert(p.clone(), cell_value(c, reads[i]));
                    }
                    Col::Extra(k) if !k.is_empty() => {
                        raw.insert(k.clone(), Value::String(c.value.clone()));
                    }
                    _ => continue,
                }
                used.push(c);
            }
            if used.is_empty() {
                if row.iter().flatten().any(|c| !c.value.trim().is_empty()) {
                    no_entity += 1;
                }
                continue;
            }
            // A row without a name column is named by its key (`C-2001`).
            if !raw.contains_key("name") {
                if let Some(k) = key_cells.first().or(used.first()) {
                    raw.insert("name".into(), Value::String(k.value.clone()));
                }
            }
            let anchor = name_cell.or(key_cells.first().copied()).unwrap_or(used[0]);
            let mut prov = cell_prov(anchor);
            prov.evidence = row_prov(chars, &used).evidence;
            let row_id = self.entity_in(row_ty, raw, prov, &row_context);
            rows += 1;
            let mut ref_entities: Vec<(usize, &str, String, &Cell)> = Vec::new();
            for (i, col) in cols.iter().enumerate() {
                let (Col::Entity { ty, rel }, Some(c)) = (col, cell(i)) else {
                    continue;
                };
                // A list cell (`Alice Kim; Bob Lee`): one entity and one relation per
                // value, each cited at that value. A relation that allows one target per
                // row keeps the first; the schema check holds the others as conflicts.
                if let Some(sep) = lists[i] {
                    let pieces = piece_cells(chars, c, sep);
                    if pieces.len() >= 2 {
                        list_cells_split[i] += 1;
                        for p in &pieces {
                            let other = self.named(ty, p);
                            if let Some((rel, row_is_source)) = rel {
                                let (s, d) = if *row_is_source {
                                    (row_id.clone(), other)
                                } else {
                                    (other, row_id.clone())
                                };
                                self.relation(rel, s, d, cell_prov(p));
                            }
                        }
                        continue;
                    }
                }
                // Collect wide-row properties owned by this referenced entity column.
                let mut extra_props: Vec<(&str, &Cell, CellRead)> = Vec::new();
                let mut ref_context = ContextUnits::new();
                for (j, other_col) in cols.iter().enumerate() {
                    if let Col::EntityProp { owner_col, prop } = other_col {
                        if *owner_col == i {
                            if let Some(pc) = cell(j) {
                                extra_props.push((prop.as_str(), pc, reads[j]));
                            }
                            if let Some((p, u)) = &col_units[j] {
                                ref_context.insert(p.to_string(), u.clone());
                            }
                        }
                    }
                }
                // The referenced entity is made from the cell even when no row of its own
                // table holds that key (`C9` in orders, not in customers). This is kept on
                // purpose: the user's schema declares the relation, so the cell is itself
                // the evidence that the entity exists (its provenance is that cell, nothing
                // is made up), identity resolution merges it into the full row when one is
                // read, and it matches `create_missing_refs` (default true), under which the
                // store creates a referenced row that is missing. The schema-less table path
                // differs because it infers the join itself: there an unmatched value only
                // shows the guess may be wrong, so it links nothing and says so in
                // `meta.warnings` (`table_induce`).
                let other = if extra_props.is_empty() {
                    self.named(ty, c)
                } else {
                    let mut ref_raw = Map::new();
                    ref_raw.insert("name".into(), Value::String(c.value.clone()));
                    if let Some(def) = self.idx.entity_type(ty) {
                        if let [k] = def.keys.as_slice() {
                            ref_raw.insert(k.clone(), Value::String(c.value.clone()));
                        }
                    }
                    let mut ref_cells: Vec<&Cell> = vec![c];
                    for (prop, pc, comma) in extra_props {
                        ref_raw.insert(prop.to_string(), cell_value(pc, comma));
                        ref_cells.push(pc);
                    }
                    let mut ref_prov = cell_prov(c);
                    ref_prov.evidence = row_prov(chars, &ref_cells).evidence;
                    self.entity_in(ty, ref_raw, ref_prov, &ref_context)
                };
                if let Some((rel, row_is_source)) = rel {
                    let prov = row_prov(chars, &[anchor, c]);
                    let (s, d) = if *row_is_source {
                        (row_id.clone(), other.clone())
                    } else {
                        (other.clone(), row_id.clone())
                    };
                    self.relation(rel, s, d, prov);
                }
                ref_entities.push((i, ty.as_str(), other, c));
            }
            // Emit unambiguous relations between distinct referenced entity types in a wide row.
            for a_idx in 0..ref_entities.len() {
                for b_idx in (a_idx + 1)..ref_entities.len() {
                    let (_, ty_a, ref id_a, cell_a) = ref_entities[a_idx];
                    let (_, ty_b, ref id_b, cell_b) = ref_entities[b_idx];
                    // An entity of the row's own type (`reports_to`) is another row's
                    // subject: this row's department is not its department.
                    if ty_a == ty_b || ty_a == row_ty || ty_b == row_ty {
                        continue;
                    }
                    let cands: Vec<(&str, bool)> = self
                        .idx
                        .schema
                        .relation_types
                        .iter()
                        .filter_map(|r| {
                            if r.source == ty_a && r.target == ty_b {
                                Some((r.name.as_str(), true))
                            } else if r.source == ty_b && r.target == ty_a {
                                Some((r.name.as_str(), false))
                            } else {
                                None
                            }
                        })
                        .collect();
                    if cands.len() == 1 {
                        let (rel_name, a_is_source) = cands[0];
                        let prov = row_prov(chars, &[cell_a, cell_b]);
                        let (s, d) = if a_is_source {
                            (id_a.clone(), id_b.clone())
                        } else {
                            (id_b.clone(), id_a.clone())
                        };
                        self.relation(rel_name, s, d, prov);
                    }
                }
            }
        }
        for (i, n) in list_cells_split.iter().enumerate().filter(|(_, n)| **n > 0) {
            debug!(
                row_type = row_ty,
                column = %t.headers.get(i).map(String::as_str).unwrap_or(""),
                separator = lists[i].map_or("", Separator::name),
                cells = n,
                "list cells split into one entity per value"
            );
        }
        if let Some(w) = left.warning(row_ty) {
            self.out.warnings.push(w);
        }
        // Rows with cells but no cell of the row entity's own (only a department, say).
        if no_entity > 0 {
            let w = format!(
                "table \"{name}\": {no_entity} of {} rows produced no {row_ty} entity",
                rows + no_entity
            );
            warn!(table = %name, row_type = row_ty, rows = rows + no_entity, no_entity, "{w}");
            self.out.warnings.push(w);
        }
        info!(
            row_type = row_ty,
            rows,
            total_rows_skipped = totals,
            footnote_rows_skipped = left.footnotes.len(),
            columns = ?cols,
            "record table extracted deterministically"
        );
    }

    /// Per column: the separator its cells write several entities with. A column of
    /// entities is split when the relation it stands for names a `separator`, or when its
    /// values prove a list ([`list_cells::column_separator`]); never when other columns
    /// describe its entity (a wide row describes one entity per cell).
    fn list_columns(
        &self,
        t: &Table,
        cols: &[Col],
        left_out: &std::collections::BTreeMap<usize, LeftOut>,
    ) -> Vec<Option<Separator>> {
        cols.iter()
            .enumerate()
            .map(|(i, col)| {
                let Col::Entity { rel, .. } = col else {
                    return None;
                };
                let header = t.headers.get(i).map(String::as_str).unwrap_or("");
                let described = cols
                    .iter()
                    .any(|c| matches!(c, Col::EntityProp { owner_col, .. } if *owner_col == i));
                if described {
                    debug!(column = %header, "entity column described by other columns; cells not split");
                    return None;
                }
                let declared = rel
                    .as_ref()
                    .and_then(|(r, _)| self.idx.relation_type(r))
                    .and_then(|d| d.separator.as_deref());
                if let Some(s) = declared {
                    let sep = Separator::parse(s);
                    match sep {
                        Some(sep) => debug!(column = %header, separator = sep.name(), "list separator declared by the schema"),
                        None => warn!(column = %header, "schema separator not understood; cells not split"),
                    }
                    return sep;
                }
                let values = t
                    .rows
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| !left_out.contains_key(k))
                    .filter_map(|(_, r)| r.get(i)?.as_ref())
                    .map(|c| c.value.as_str());
                list_cells::column_separator(header, values)
            })
            .collect()
    }

    /// Unpivots `label, period1, period2, ...` into one entity per cell. False when no
    /// entity type fits.
    fn pivot_table(&mut self, schema: &OntologySchema, t: &Table, chars: &[char]) -> bool {
        let label_h = fold(strip_unit(&t.headers[0]));
        for et in &schema.entity_types {
            let label_p = et.properties.keys().find(|p| fold(p) == label_h);
            let value_p = et.properties.iter().find(|(p, d)| {
                Some(*p) != label_p
                    && matches!(
                        d.prop_type.to_lowercase().as_str(),
                        "number" | "float" | "integer" | "int"
                    )
            });
            let col_p = et.properties.iter().find(|(p, d)| {
                Some(*p) != label_p
                    && Some(*p) != value_p.map(|v| v.0)
                    && p.as_str() != "name"
                    && matches!(
                        d.prop_type.to_lowercase().as_str(),
                        "string" | "text" | "date"
                    )
            });
            let (Some(label_p), Some((value_p, _)), Some((col_p, _))) = (label_p, value_p, col_p)
            else {
                continue;
            };
            let label_ty = schema
                .entity_types
                .iter()
                .find(|o| o.name != et.name && type_names(o).contains(&label_h))
                .map(|o| o.name.clone());
            let rel = label_ty.as_ref().and_then(|lt| {
                schema.relation_types.iter().find_map(|r| {
                    if r.source == et.name && &r.target == lt {
                        Some((r.name.clone(), true))
                    } else if &r.source == lt && r.target == et.name {
                        Some((r.name.clone(), false))
                    } else {
                        None
                    }
                })
            });
            let (mut cells, mut totals) = (0usize, 0usize);
            let mut labels: HashMap<String, String> = HashMap::new();
            let comma_read = if decimal_comma_column(
                t.rows
                    .iter()
                    .flat_map(|r| r.iter().skip(1).flatten())
                    .map(|c| c.value.as_str()),
            ) {
                CellRead::DecimalComma
            } else {
                CellRead::Text
            };
            for row in &t.rows {
                let Some(Some(lc)) = row.first() else {
                    continue;
                };
                if is_total_label(&lc.value) {
                    totals += 1;
                    continue;
                }
                for (j, h) in t.headers.iter().enumerate().skip(1) {
                    let Some(Some(vc)) = row.get(j) else { continue };
                    if is_total_label(h) {
                        continue;
                    }
                    let mut raw = Map::new();
                    raw.insert(label_p.clone(), Value::String(lc.value.clone()));
                    raw.insert(col_p.clone(), Value::String(h.clone()));
                    raw.insert(value_p.clone(), cell_value(vc, comma_read));
                    raw.insert(
                        "name".into(),
                        Value::String(format!("{} {}", lc.value, h.trim())),
                    );
                    let mut prov = cell_prov(vc);
                    prov.evidence = row_prov(chars, &[lc, vc]).evidence;
                    let fig = self.entity(&et.name, raw, prov);
                    cells += 1;
                    if let Some(lt) = &label_ty {
                        let lid = match labels.get(&lc.value) {
                            Some(id) => id.clone(),
                            None => {
                                let id = self.named(lt, lc);
                                labels.insert(lc.value.clone(), id.clone());
                                id
                            }
                        };
                        if let Some((r, fig_is_source)) = &rel {
                            let p = row_prov(chars, &[lc, vc]);
                            let (s, d) = if *fig_is_source {
                                (fig.clone(), lid)
                            } else {
                                (lid, fig.clone())
                            };
                            self.relation(r, s, d, p);
                        }
                    }
                }
            }
            info!(entity_type = %et.name, cells, total_rows_skipped = totals, "pivot table unpivoted");
            return true;
        }
        false
    }
}

/// A table with row labels down the first column and periods or other values across:
/// most headers after the first carry a digit and most cells are numbers.
fn is_pivot(t: &Table) -> bool {
    if t.headers.len() < 3 {
        return false;
    }
    let across = &t.headers[1..];
    let digit_heads = across
        .iter()
        .filter(|h| h.chars().any(|c| c.is_ascii_digit()))
        .count();
    let (mut num, mut all) = (0usize, 0usize);
    for row in &t.rows {
        for c in row.iter().skip(1).flatten() {
            all += 1;
            let words = c.value.chars().any(char::is_alphabetic);
            if !words && parse_number(&c.value).is_some() {
                num += 1;
            }
        }
    }
    digit_heads * 2 > across.len() && all > 0 && num * 10 >= all * 8
}

fn same_headers(a: &[String], b: &[String]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| fold(strip_unit(x)) == fold(strip_unit(y)))
}

fn looks_like_data_row(cells: &[String]) -> bool {
    cells.iter().any(|c| {
        let t = c.trim();
        !t.is_empty()
            && (t.chars().any(|ch| ch.is_ascii_digit()) || t.starts_with('$') || t.ends_with('%'))
    })
}

/// Splits a PDF-layout pipe-delimited line (`A | B | C`) into cells with exact char offsets.
fn split_pipe_row(line: &str, line_start: usize) -> Option<Vec<Option<Cell>>> {
    if !line.contains(" | ") {
        return None;
    }
    let mut cells: Vec<Option<Cell>> = Vec::new();
    let mut byte_pos = 0usize;
    let mut char_pos = line_start;
    for part in line.split(" | ") {
        let lead = part.chars().take_while(|c| c.is_whitespace()).count();
        let trimmed = part.trim();
        if trimmed.is_empty() {
            cells.push(None);
        } else {
            let cs = char_pos + lead;
            let ce = cs + trimmed.chars().count();
            cells.push(Some(Cell {
                value: trimmed.to_string(),
                char_start: cs,
                char_end: ce,
            }));
        }
        let part_chars = part.chars().count();
        char_pos += part_chars + 3; // " | " is 3 chars
        byte_pos += part.len() + 3;
        let _ = byte_pos;
    }
    (cells.len() >= 2 && cells.iter().any(Option::is_some)).then_some(cells)
}

type TableSpans = Vec<(usize, usize)>;
type ParsedTables = (Vec<(Table, TableSpans)>, TableSpans);

/// Parses pipe-delimited tables emitted by `oa-convert`'s PDF layout (`cell | cell`),
/// stitching consecutive multi-page blocks (both repeated-header and headerless
/// continuations) into one logical table while preserving each cell's original char offsets
/// (and thus its original PDF page provenance via `LocatorMap`).
fn parse_pipe_tables(text: &str, schema: &OntologySchema) -> Option<ParsedTables> {
    let mut lines: Vec<(usize, &str, usize)> = Vec::new();
    let mut offset = 0usize;
    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        let len = raw.chars().count();
        lines.push((offset, line, offset + line.chars().count()));
        offset += len + 1;
    }

    let mut tables: Vec<(Table, Vec<(usize, usize)>)> = Vec::new();
    let mut prose: Vec<(usize, usize)> = Vec::new();
    let mut prose_start: Option<usize> = None;
    let mut prose_end: usize = 0;

    let flush_prose = |ps: &mut Option<usize>, pe: usize, prose: &mut Vec<(usize, usize)>| {
        if let Some(s) = ps.take() {
            if pe > s {
                prose.push((s, pe));
            }
        }
    };

    let mut i = 0usize;
    while i < lines.len() {
        let (off, line, end) = lines[i];
        if let Some(first_row) = split_pipe_row(line, off) {
            let width = first_row.len();
            let block_start = off;
            let mut block_end = end;
            let mut block_rows: Vec<Vec<Option<Cell>>> = vec![first_row];
            let mut j = i + 1;
            while j < lines.len() {
                let (roff, rline, rend) = lines[j];
                let Some(rcells) = split_pipe_row(rline, roff) else {
                    break;
                };
                if rcells.len() != width {
                    break;
                }
                block_end = rend;
                block_rows.push(rcells);
                j += 1;
            }
            let first_texts: Vec<String> = block_rows[0]
                .iter()
                .map(|c| c.as_ref().map(|x| x.value.clone()).unwrap_or_default())
                .collect();

            // Check if this pipe block continues the previous logical table across a page break.
            let stitched = if let Some((prev, prev_spans)) = tables.last_mut() {
                if prev.headers.len() == width {
                    if same_headers(&prev.headers, &first_texts) {
                        prev.rows.extend(block_rows.drain(1..));
                        prev_spans.push((block_start, block_end));
                        true
                    } else if map_columns(schema, &first_texts, &[]).is_none()
                        && looks_like_data_row(&first_texts)
                    {
                        prev.rows.append(&mut block_rows);
                        prev_spans.push((block_start, block_end));
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if stitched {
                flush_prose(&mut prose_start, prose_end, &mut prose);
                i = j;
                continue;
            }

            if block_rows.len() >= 2 {
                flush_prose(&mut prose_start, prose_end, &mut prose);
                let data_rows = block_rows.split_off(1);
                tables.push((
                    Table {
                        headers: first_texts,
                        rows: data_rows,
                        header_rows: 0,
                    },
                    vec![(block_start, block_end)],
                ));
                i = j;
                continue;
            }
            // A lone pipe line that does not continue a table stays prose.
        }
        if !line.trim().is_empty() {
            prose_start.get_or_insert(off);
            prose_end = end;
        }
        i += 1;
    }
    flush_prose(&mut prose_start, prose_end, &mut prose);
    (!tables.is_empty()).then_some((tables, prose))
}

/// Stitches consecutive structured tables (e.g. Markdown tables split across pages)
/// whose headers match after folding.
fn stitch_tables(tables: Vec<Table>) -> Vec<(Table, Vec<(usize, usize)>)> {
    let mut out: Vec<(Table, Vec<(usize, usize)>)> = Vec::new();
    for t in tables {
        let span = table_span(&t);
        if let Some((prev, spans)) = out.last_mut() {
            if same_headers(&prev.headers, &t.headers) {
                prev.rows.extend(t.rows);
                spans.push(span);
                continue;
            }
        }
        out.push((t, vec![span]));
    }
    out
}

fn parse_tables(
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    columns: Option<&Columns>,
) -> Option<ParsedTables> {
    let mut tables = if let Some(parsed) = structured_ext::detect_and_parse_extended(text, mime) {
        let tables = match parsed.kind {
            structured_ext::ExtendedKind::Toml => {
                structured_ext::parse_toml_tables_by_name(text).unwrap_or(parsed.tables)
            }
            _ => parsed.tables,
        };
        (stitch_tables(tables), parsed.prose)
    } else {
        parse_pipe_tables(text, schema)?
    };
    if let Some(cols) = columns {
        for (t, _) in &mut tables.0 {
            apply_columns(t, cols, schema);
        }
    }
    Some(tables)
}

/// What a statistics file says of a table's columns, applied before its headers are
/// matched: a coded cell reads as its label (its char range, and so its evidence, stays
/// on the code), and a header that matches no property is matched by its variable label
/// (`q1` labelled `Gender` fills `gender`).
fn apply_columns(t: &mut Table, cols: &Columns, schema: &OntologySchema) {
    let info: Vec<Option<&crate::preprocess::datafile::Column>> =
        t.headers.iter().map(|h| cols.get(h)).collect();
    let mut relabelled = 0usize;
    for row in &mut t.rows {
        for (cell, col) in row.iter_mut().zip(&info) {
            if let (Some(cell), Some(col)) = (cell.as_mut(), col) {
                if let Some(l) = col.label_of(&cell.value) {
                    cell.value = l.to_string();
                    relabelled += 1;
                }
            }
        }
    }
    let base = header_match::plan(schema, &t.headers, &t.rows);
    let alt: Vec<String> = t
        .headers
        .iter()
        .zip(&info)
        .zip(&base.columns)
        .map(
            |((h, col), role)| match (role, col.and_then(|c| c.label.as_ref())) {
                (None, Some(label)) => label.clone(),
                _ => h.clone(),
            },
        )
        .collect();
    let mut by_label = 0usize;
    if alt != t.headers {
        let with_labels = header_match::plan(schema, &alt, &t.rows);
        let base_hits = base.columns.iter().filter(|c| c.is_some()).count();
        let hits = with_labels.columns.iter().filter(|c| c.is_some()).count();
        if hits > base_hits || (base.row_type.is_none() && with_labels.row_type.is_some()) {
            for (i, role) in with_labels.columns.iter().enumerate() {
                if base.columns[i].is_none() && role.is_some() {
                    debug!(column = %t.headers[i], label = %alt[i], "column matched by its variable label");
                    t.headers[i] = alt[i].clone();
                    by_label += 1;
                }
            }
        }
    }
    info!(
        format = cols.format,
        cells_relabelled = relabelled,
        columns_matched_by_label = by_label,
        "variable and value labels applied to a record table"
    );
}

/// The record tables of `text`, or `None` when it has no table the schema maps (the
/// caller then takes its usual route).
pub(super) fn extract(
    source: &str,
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    idx: &SchemaIndex,
    mode: SchemaMode,
    columns: Option<&Columns>,
) -> Option<TableFacts> {
    let (tables, mut prose) = parse_tables(text, mime, schema, columns)?;
    let plans: Vec<Option<ColumnPlan>> = tables
        .iter()
        .map(|(t, _)| map_columns(schema, &t.headers, &t.rows))
        .collect();
    let pivots: Vec<bool> = tables
        .iter()
        .zip(&plans)
        .map(|((t, _), p)| p.is_none() && is_pivot(t))
        .collect();
    if plans.iter().all(Option::is_none) && !pivots.iter().any(|p| *p) {
        debug!(
            tables = tables.len(),
            "no table maps to one entity type; usual table route"
        );
        return None;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut b = Builder {
        idx,
        mode,
        out: TableFacts::default(),
        next: 0,
    };
    let mut prev_end = 0usize;
    for (k, (((t, spans), plan), pivot)) in tables.iter().zip(&plans).zip(&pivots).enumerate() {
        let span = spans.first().copied().unwrap_or_else(|| table_span(t));
        let title_unit = stated_unit_above(&chars, prev_end, span.0);
        prev_end = prev_end.max(spans.last().map_or(span.1, |s| s.1));
        match plan {
            Some((ty, cols, unmatched)) => {
                let name = if tables.len() == 1 {
                    source.to_string()
                } else {
                    format!("{source} #{}", k + 1)
                };
                b.record_table(&name, t, ty, cols, &chars, title_unit.as_deref());
                b.out.tables_mapped += 1;
                // Strict mode leaves these columns out; other modes keep them as
                // undeclared properties.
                if mode == SchemaMode::Strict {
                    for w in unmatched {
                        warn!(row_type = %ty, "{w}");
                        b.out.warnings.push(w.clone());
                    }
                }
            }
            None if *pivot => {
                if b.pivot_table(schema, t, &chars) {
                    b.out.tables_mapped += 1;
                } else {
                    let msg = format!(
                        "pivot table with columns [{}] at chars {}-{} was not unpivoted: no entity type has a property for its row label, its column header and a number; its values are not in the result",
                        t.headers.join(", "),
                        span.0,
                        span.1
                    );
                    warn!("{msg}");
                    b.out.warnings.push(msg);
                }
            }
            None => {
                debug!(headers = ?t.headers, "table maps to no entity type; read as prose");
                prose.extend(spans.iter().copied());
            }
        }
    }
    prose.sort();
    b.out.prose = prose;
    Some(b.out)
}

/// The unit a title or note line above a table states (`(단위: g)`, `Unit: kg`): the
/// lines between the end of the table before it (`from`) and its first cell (`to`), the
/// nearest six of them.
fn stated_unit_above(chars: &[char], from: usize, to: usize) -> Option<String> {
    let (from, to) = (from.min(chars.len()), to.min(chars.len()));
    if from >= to {
        return None;
    }
    let above: String = chars[from..to].iter().collect();
    above
        .lines()
        .rev()
        .filter(|l| !l.trim().is_empty())
        .take(6)
        .find_map(table_rows::stated_unit)
}

/// Char range a table's cells cover.
fn table_span(t: &Table) -> (usize, usize) {
    let cells = t.rows.iter().flatten().flatten();
    let s = cells.clone().map(|c| c.char_start).min().unwrap_or(0);
    let e = cells.map(|c| c.char_end).max().unwrap_or(s);
    (s, e)
}

/// True when `text` holds a table this module reads (a record table or a pivot table).
pub fn applies(text: &str, mime: &str, schema: &OntologySchema, columns: Option<&Columns>) -> bool {
    let Some((tables, _)) = parse_tables(text, mime, schema, columns) else {
        return false;
    };
    tables
        .iter()
        .any(|(t, _)| map_columns(schema, &t.headers, &t.rows).is_some() || is_pivot(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_and_totals() {
        assert_eq!(strip_unit("Price (USD)"), "Price");
        assert_eq!(strip_unit("(note)"), "(note)");
        assert!(is_total_label("Total"));
        assert!(is_total_label("Grand Total"));
        assert!(is_total_label("합계"));
        assert!(!is_total_label("Totalenergies Holdings Group"));
        assert_eq!(snake("Stock status"), "stock_status");
    }

    #[test]
    fn multipage_table_stitches_repeated_headers_and_continuations() {
        let schema: OntologySchema = serde_yaml::from_str(
            r#"
entity_types:
  - name: Contract
    properties:
      contract_id: { type: string, required: true }
      value_usd: { type: number }
      signed_on: { type: date }
    keys: [contract_id]
  - name: Company
    properties:
      name: { type: string, required: true }
    keys: [name]
relation_types:
  - { name: WITH_SUPPLIER, source: Contract, target: Company }
"#,
        )
        .unwrap();
        let idx = SchemaIndex::new(&schema);

        // Simulated multi-page PDF text joined with "\n\n" between pages:
        // Page 1 has the table header + 2 rows, page 2 repeats the header + 1 row,
        // page 3 continues without repeating the header + 1 row and trailing prose.
        let page1 = "Supplier contracts 2024\n\nContract ID | Supplier | Value (USD) | Signed on\nC-3001 | Borealis Metals | 480,000 | 2024-07-02\nC-3002 | Cobalt Freight | 125,000 | 2024-08-15";
        let page2 = "Contract ID | Supplier | Value (USD) | Signed on\nC-3003 | Delta Polymers | 92,500 | 2024-09-01";
        let page3 = "C-3004 | Ember Logistics | 310,000 | 2024-10-20\n\nContract C-3004 was signed by Tom Becker.";
        let text = format!("{page1}\n\n{page2}\n\n{page3}");
        let page2_start = page1.chars().count() + 2;
        let page3_start = page2_start + page2.chars().count() + 2;

        let facts = extract(
            "contracts.pdf",
            &text,
            "application/pdf",
            &schema,
            &idx,
            SchemaMode::Strict,
            None,
        )
        .expect("multipage PDF pipe table should be extracted");
        assert_eq!(
            facts.tables_mapped, 1,
            "all three pages stitch into one logical table"
        );

        let contracts: Vec<&Entity> = facts
            .entities
            .iter()
            .filter(|e| e.entity_type == "Contract")
            .collect();
        assert_eq!(
            contracts.len(),
            4,
            "repeated header must not become an entity"
        );
        assert_eq!(facts.relations.len(), 4);
        assert!(facts
            .relations
            .iter()
            .all(|r| r.relation_type == "WITH_SUPPLIER"));

        let pos = |cid: &str| {
            contracts
                .iter()
                .find(|e| e.properties.get("contract_id") == Some(&Value::String(cid.into())))
                .and_then(|e| e.provenance.first())
                .and_then(|p| p.char_start)
                .unwrap()
        };
        assert!(pos("C-3001") < page2_start);
        assert!(pos("C-3002") < page2_start);
        assert!(pos("C-3003") >= page2_start && pos("C-3003") < page3_start);
        assert!(pos("C-3004") >= page3_start);
        assert!(
            !facts.prose.is_empty(),
            "surrounding prose must be preserved"
        );
    }

    #[test]
    fn wide_row_decomposes_entities_properties_and_relations() {
        let schema: OntologySchema = serde_yaml::from_str(
            r#"
entity_types:
  - name: Contract
    properties:
      contract_id: { type: string, required: true }
      title: { type: string }
      value_usd: { type: number }
      signed_on: { type: date }
      status: { type: string }
    keys: [contract_id]
  - name: Company
    properties:
      name: { type: string, required: true }
      country: { type: string }
      industry: { type: string }
    keys: [name]
  - name: Person
    properties:
      name: { type: string, required: true }
      role: { type: string }
      email: { type: string }
    keys: [name]
relation_types:
  - { name: WITH_SUPPLIER, source: Contract, target: Company }
  - { name: OWNED_BY, source: Contract, target: Person }
  - { name: WORKS_FOR, source: Person, target: Company }
"#,
        )
        .unwrap();
        let idx = SchemaIndex::new(&schema);

        let csv = "\
Contract ID,Title,Value (USD),Signed On,Status,Supplier,Supplier Country,Supplier Industry,Owner,Owner Role,Owner Email
C-5001,Alloy Supply,480000,2024-07-02,Active,Borealis Metals,Sweden,Mining,Elena Vance,VP Procurement,elena@borealis.se
C-5002,Freight SLA,125000,2024-08-15,Pending,Cobalt Freight,Germany,Logistics,Jonas Lind,Director,jonas@cobalt.de
";
        let facts = extract(
            "t.csv",
            csv,
            "text/csv",
            &schema,
            &idx,
            SchemaMode::Strict,
            None,
        )
        .expect("wide row CSV should be extracted");
        assert_eq!(facts.tables_mapped, 1);

        let c1 = facts
            .entities
            .iter()
            .find(|e| {
                e.entity_type == "Contract"
                    && e.properties.get("contract_id") == Some(&Value::String("C-5001".into()))
            })
            .expect("C-5001 contract");
        assert_eq!(
            c1.properties.get("title"),
            Some(&Value::String("Alloy Supply".into()))
        );
        assert_eq!(
            c1.properties.get("status"),
            Some(&Value::String("Active".into()))
        );
        assert!(c1.properties.get("value_usd").is_some_and(Value::is_number));
        assert!(!c1.properties.contains_key("supplier_country"));
        assert!(!c1.properties.contains_key("owner_email"));

        let company = facts
            .entities
            .iter()
            .find(|e| {
                e.entity_type == "Company"
                    && e.properties.get("name") == Some(&Value::String("Borealis Metals".into()))
            })
            .expect("Borealis Metals company");
        assert_eq!(
            company.properties.get("country"),
            Some(&Value::String("Sweden".into()))
        );
        assert_eq!(
            company.properties.get("industry"),
            Some(&Value::String("Mining".into()))
        );

        let person = facts
            .entities
            .iter()
            .find(|e| {
                e.entity_type == "Person"
                    && e.properties.get("name") == Some(&Value::String("Elena Vance".into()))
            })
            .expect("Elena Vance person");
        assert_eq!(
            person.properties.get("role"),
            Some(&Value::String("VP Procurement".into()))
        );
        assert_eq!(
            person.properties.get("email"),
            Some(&Value::String("elena@borealis.se".into()))
        );

        let rel_types: Vec<&str> = facts
            .relations
            .iter()
            .map(|r| r.relation_type.as_str())
            .collect();
        assert_eq!(
            rel_types.iter().filter(|&&t| t == "WITH_SUPPLIER").count(),
            2
        );
        assert_eq!(rel_types.iter().filter(|&&t| t == "OWNED_BY").count(), 2);
        assert_eq!(rel_types.iter().filter(|&&t| t == "WORKS_FOR").count(), 2);
    }
}
