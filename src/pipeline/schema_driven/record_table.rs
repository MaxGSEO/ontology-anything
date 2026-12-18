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
//! * A **junction table** (`student_id, course_id, grade`) has no row type: its key columns
//!   name the entities and each row is one relation, with the other columns as its
//!   properties ([`header_match::junction`]).
//! * Total rows (`Total`, `Subtotal`, `Average`, `합계`, ...) and footnote rows (`※ ...`,
//!   `Note: ...`) are not entities ([`crate::schema::table_rows`]); a warning says which
//!   rows were left out.
//! * A pivot table (row labels down, periods across) is unpivoted when one entity type has
//!   a property for the row label, one for the column header and a number for the cell;
//!   otherwise it is left out with a warning.
//!
//! Every value is a verbatim cell, so every fact is grounded at its cell's char range.

use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::{debug, info, warn};

use super::{
    decimal_comma_column, declared_unit, fold, held_relation_value, normalize_properties_in,
    parse_number, read_number, relation_values, temporal_kind, ContextUnits, SchemaIndex,
    ValueReject,
};
use crate::ir::temporal::{self, DayMonthOrder};
use crate::ir::{Entity, HeldFact, HeldReason, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v2::structured::header_match::{
    self, exact_prop,
    junction::{single_key, Undecided},
    relation_prop_columns, strip_name_id_suffix, strip_unit, HeaderRole,
};
use crate::pipeline::grounded_v2::structured::{Cell, Table};
use crate::pipeline::grounded_v3::structured_ext;
use crate::pipeline::grounded_v5::borrow_full_text;
use crate::preprocess::datafile::Columns;
use crate::preprocess::PreprocessedInput;
use crate::schema::list_cells::{self, Separator};
use crate::schema::table_rows::{self, is_total_label, LeftOut, LeftOutRows, RowScan};
use crate::schema::units;
use crate::schema::{EntityTypeDef, OntologySchema, PropertyDef, SchemaMode};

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
    /// A property of a relation the row states, and of nothing else.
    RelationProp,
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

/// How one table is read: what each of its columns is. [`HeaderRole`]s come from
/// [`header_match`], whose rules the grounded table route shares.
#[derive(Debug, Clone)]
struct ColumnPlan {
    /// The entity type of a row; `None` for a junction table.
    row_ty: Option<String>,
    cols: Vec<Col>,
    /// The table column each of `cols` reads: itself, but for the second roles at the end
    /// (an order line's `order_id` is its own property and a reference to the order).
    at: Vec<usize>,
    /// Relations between two entity columns, by their index in `cols`: relation, source,
    /// target.
    links: Vec<(String, usize, usize)>,
    /// Entity columns whose relation is not known.
    undecided: Vec<Undecided>,
    /// A warning per column that matches nothing in the schema.
    warnings: Vec<String>,
}

impl ColumnPlan {
    /// The relations a row can state.
    fn relations(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for c in &self.cols {
            if let Col::Entity {
                rel: Some((r, _)), ..
            } = c
            {
                out.push(r);
            }
        }
        out.extend(self.links.iter().map(|(r, _, _)| r.as_str()));
        out.sort_unstable();
        out.dedup();
        out
    }

    /// True when a model could say which relation the rows of this table state.
    fn needs_model(&self) -> bool {
        self.row_ty.is_none() && self.undecided.iter().any(|u| !u.relations.is_empty())
    }
}

/// Reads a table's headers: its row type or its junction, and each column's role. `None`
/// when no entity type has at least two of the headers as properties or keys and no header
/// is a type's key.
fn map_columns(
    schema: &OntologySchema,
    headers: &[String],
    rows: &[Vec<Option<Cell>>],
    title: Option<&str>,
) -> Option<ColumnPlan> {
    let plan = header_match::plan_named(schema, headers, rows, title);
    if plan.row_type.is_none() && plan.junction.is_none() {
        return None;
    }
    let row_ty = plan.row_type.clone();
    let is_row = |t: &String| Some(t) == row_ty.as_ref();
    let mut cols: Vec<Col> = headers
        .iter()
        .zip(&plan.columns)
        .map(|(h, role)| match role {
            Some(HeaderRole::Name(t)) if is_row(t) => Col::Name,
            Some(HeaderRole::Prop(t, p)) if is_row(t) => Col::Prop(p.clone()),
            Some(HeaderRole::Entity { ty, rel }) => Col::Entity {
                ty: ty.clone(),
                rel: rel.clone(),
            },
            _ => Col::Extra(snake(h)),
        })
        .collect();
    let mut at: Vec<usize> = (0..headers.len()).collect();
    for (c, role) in &plan.references {
        if let HeaderRole::Entity { ty, rel } = role {
            cols.push(Col::Entity {
                ty: ty.clone(),
                rel: rel.clone(),
            });
            at.push(*c);
        }
    }
    // Second pass: attach wide-row secondary columns to their referenced entity columns,
    // first those the plan gives another type's property (`dept_location`).
    for j in 0..headers.len() {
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
        if plan.junction.is_some() {
            continue;
        }
        if let Some(ep) = ref_entity_prop(schema, headers, &cols[..headers.len()], j) {
            cols[j] = ep;
        }
    }
    let links = match &plan.junction {
        Some(j) => j.links.clone(),
        None => row_ty
            .as_deref()
            .map(|t| links_between_references(schema, t, &cols))
            .unwrap_or_default(),
    };
    let mut out = ColumnPlan {
        undecided: plan
            .junction
            .as_ref()
            .map_or_else(|| plan.undecided.clone(), |j| j.undecided.clone()),
        row_ty,
        cols,
        at,
        links,
        warnings: Vec::new(),
    };
    let taken = out.entity_columns();
    let stated: HashSet<usize> = out
        .relations()
        .into_iter()
        .flat_map(|r| relation_prop_columns(schema, r, headers, &taken))
        .map(|(_, c)| c)
        .collect();
    for c in stated {
        if matches!(out.cols[c], Col::Extra(_)) {
            out.cols[c] = Col::RelationProp;
        }
    }
    let unmatched: Vec<usize> = out
        .cols
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c, Col::Extra(_)))
        .map(|(i, _)| i)
        .collect();
    out.warnings = plan.warnings(headers, &unmatched);
    Some(out)
}

impl ColumnPlan {
    /// Table columns whose only role is to name an entity.
    fn entity_columns(&self) -> Vec<usize> {
        self.cols
            .iter()
            .zip(&self.at)
            .filter(|(c, _)| matches!(c, Col::Entity { .. }))
            .map(|(_, at)| *at)
            .collect()
    }
}

/// The relations between distinct referenced types of a wide row: a pair of entity columns
/// that exactly one relation joins.
fn links_between_references(
    schema: &OntologySchema,
    row_ty: &str,
    cols: &[Col],
) -> Vec<(String, usize, usize)> {
    let refs: Vec<(usize, &str)> = cols
        .iter()
        .enumerate()
        .filter_map(|(i, c)| match c {
            Col::Entity { ty, .. } => Some((i, ty.as_str())),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    for (x, (a, ty_a)) in refs.iter().enumerate() {
        for (b, ty_b) in &refs[x + 1..] {
            // An entity of the row's own type (`reports_to`) is another row's subject:
            // this row's department is not its department.
            if ty_a == ty_b || *ty_a == row_ty || *ty_b == row_ty {
                continue;
            }
            let cands: Vec<(&str, bool)> = schema
                .relation_types
                .iter()
                .filter_map(|r| {
                    if r.source == *ty_a && r.target == *ty_b {
                        Some((r.name.as_str(), true))
                    } else if r.source == *ty_b && r.target == *ty_a {
                        Some((r.name.as_str(), false))
                    } else {
                        None
                    }
                })
                .collect();
            if let [(rel, a_is_source)] = cands.as_slice() {
                let (s, t) = if *a_is_source { (*a, *b) } else { (*b, *a) };
                out.push((rel.to_string(), s, t));
            }
        }
    }
    out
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

fn is_number(p: &PropertyDef) -> bool {
    matches!(
        p.prop_type.to_lowercase().as_str(),
        "number" | "float" | "integer" | "int"
    )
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

/// How the cells of a column are read for the property `def` it holds: whether its numbers
/// use a decimal comma, and the day-month order its dates prove (`13/02/2024` makes the
/// column's `04/02/2024` 4 February).
fn column_read(
    header: &str,
    prop: &str,
    def: Option<&PropertyDef>,
    rows: &[Vec<Option<Cell>>],
    col: usize,
) -> CellRead {
    let values = || {
        rows.iter()
            .filter_map(move |r| r.get(col)?.as_ref())
            .map(|c| c.value.as_str())
    };
    if let Some(kind) = def.and_then(|d| temporal_kind(&d.prop_type)) {
        let order = temporal::infer_day_month_order(values());
        info!(column = %header, property = %prop, kind, order = order.as_str(), "date column read with its day-month order");
        return CellRead::Temporal {
            datetime: kind == "datetime",
            order,
        };
    }
    if def.is_some_and(is_number) && decimal_comma_column(values()) {
        CellRead::DecimalComma
    } else {
        CellRead::Text
    }
}

/// The unit of a column's values for the property `def`: the one its header names
/// (`Weight (g)`), else the one the title or a footnote states (`stated`) when it measures
/// what the property declares.
fn column_unit(
    header: &str,
    prop: &str,
    def: Option<&PropertyDef>,
    stated: Option<&str>,
) -> Option<String> {
    let declared = def.and_then(declared_unit)?;
    let unit = units::header_unit(header)
        .map(|u| u.symbol.to_string())
        .or_else(|| {
            let s = stated?;
            units::lookup(s)
                .filter(|u| u.dim == declared.dim)
                .map(|_| s.to_string())
        })?;
    info!(column = %header, property = %prop, unit = %unit, declared = declared.symbol, "column unit read from its header or the table title");
    Some(unit)
}

/// The columns of one table that hold the properties of one relation.
pub(crate) struct RelationColumns {
    pub rel: String,
    defs: BTreeMap<String, PropertyDef>,
    cols: Vec<(String, usize, CellRead)>,
    context: ContextUnits,
}

impl RelationColumns {
    /// `taken` columns name entities and hold no property.
    pub(crate) fn new(
        schema: &OntologySchema,
        rel: &str,
        headers: &[String],
        rows: &[Vec<Option<Cell>>],
        taken: &[usize],
        stated_unit: Option<&str>,
    ) -> Self {
        let defs = schema.relation_properties(rel);
        let mut context = ContextUnits::new();
        let cols = relation_prop_columns(schema, rel, headers, taken)
            .into_iter()
            .map(|(prop, c)| {
                let def = defs.get(&prop);
                if let Some(u) = column_unit(&headers[c], &prop, def, stated_unit) {
                    context.insert(prop.clone(), u);
                }
                let read = column_read(&headers[c], &prop, def, rows, c);
                (prop, c, read)
            })
            .collect();
        Self {
            rel: rel.to_string(),
            defs,
            cols,
            context,
        }
    }

    /// The table columns read.
    pub(crate) fn columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.cols.iter().map(|(_, c, _)| *c)
    }

    /// The relation's properties in one row, typed, and the values the schema did not let
    /// in. Only the properties `wanted` picks are read.
    pub(crate) fn read(
        &self,
        idx: &SchemaIndex,
        row: &[Option<Cell>],
        wanted: impl Fn(&str) -> bool,
    ) -> (BTreeMap<String, Value>, Vec<ValueReject>) {
        let mut raw = Map::new();
        for (prop, c, read) in self.cols.iter().filter(|(p, _, _)| wanted(p)) {
            if let Some(Some(cell)) = row.get(*c) {
                raw.insert(prop.clone(), cell_value(cell, *read));
            }
        }
        if raw.is_empty() {
            return Default::default();
        }
        relation_values(idx, &self.rel, &self.defs, raw, &self.context)
    }
}

/// One table, with how its columns are read.
struct TableRead<'t> {
    t: &'t Table,
    plan: &'t ColumnPlan,
    chars: &'t [char],
    /// Per plan column: how its cells are read, and the unit its values are in.
    reads: Vec<CellRead>,
    col_units: Vec<Option<(String, String)>>,
    /// Per relation the rows state: the columns with its properties.
    relation_cols: Vec<RelationColumns>,
    /// Per plan column: the separator of its list cells.
    lists: Vec<Option<Separator>>,
    left_out: BTreeMap<usize, LeftOut>,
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

    /// The key a reference cell gives an entity of `ty`.
    fn reference_key(&self, ty: &str) -> Option<String> {
        let def = self.idx.entity_type(ty)?;
        match def.keys.as_slice() {
            [k] => Some(k.clone()),
            _ => single_key(self.idx.schema, def).map(str::to_string),
        }
    }

    /// An entity named by one cell: `name` and, when the type is keyed by one property,
    /// that key too.
    fn named(&mut self, ty: &str, c: &Cell) -> String {
        let mut raw = Map::new();
        raw.insert("name".into(), Value::String(c.value.clone()));
        if let Some(k) = self.reference_key(ty) {
            raw.insert(k, Value::String(c.value.clone()));
        }
        self.entity(ty, raw, cell_prov(c))
    }

    fn relation(&mut self, rel: &str, src: String, dst: String, prov: Provenance) {
        self.relation_with(rel, src, dst, prov, BTreeMap::new())
    }

    /// A relation with the properties `row` gives it; a value the schema does not let in is
    /// held, and the relation stays. `label` names the two ends.
    #[allow(clippy::too_many_arguments)]
    fn relation_of_row(
        &mut self,
        rel: &str,
        (src, dst): (String, String),
        prov: Provenance,
        stated: &[RelationColumns],
        row: &[Option<Cell>],
        label: impl Fn() -> String,
    ) {
        let idx = self.idx;
        let (props, rejects) = stated
            .iter()
            .find(|c| c.rel == rel)
            .map(|c| c.read(idx, row, |_| true))
            .unwrap_or_default();
        for r in rejects {
            self.out
                .held
                .push(held_relation_value(rel, &label(), r, Some(prov.clone())));
        }
        self.relation_with(rel, src, dst, prov, props);
    }

    fn relation_with(
        &mut self,
        rel: &str,
        src: String,
        dst: String,
        prov: Provenance,
        properties: BTreeMap<String, Value>,
    ) {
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
            properties,
            provenance: vec![prov],
            confidence: Some(1.0),
        });
    }

    fn record_table(
        &mut self,
        name: &str,
        t: &Table,
        plan: &ColumnPlan,
        chars: &[char],
        title_unit: Option<&str>,
    ) {
        let cols = &plan.cols;
        let left_out = RowScan::over(&t.rows);
        let footnote_unit = left_out.values().find_map(|l| match l {
            LeftOut::Footnote(text) => table_rows::stated_unit(text),
            LeftOut::Total => None,
        });
        let stated = title_unit.map(str::to_string).or(footnote_unit);
        let header = |i: usize| t.headers.get(plan.at[i]).map(String::as_str).unwrap_or("");
        // The declared property each column holds, with the type it is declared on.
        let held_property = |i: usize| -> Option<(Option<&PropertyDef>, &String)> {
            let (owner, prop) = match &cols[i] {
                Col::Prop(p) => (plan.row_ty.as_deref()?, p),
                Col::EntityProp { owner_col, prop } => match &cols[*owner_col] {
                    Col::Entity { ty, .. } => (ty.as_str(), prop),
                    _ => return None,
                },
                _ => return None,
            };
            let def = self.idx.entity_type(owner);
            Some((def.and_then(|d| d.properties.get(prop)), prop))
        };
        let reads: Vec<CellRead> = (0..cols.len())
            .map(|i| match held_property(i) {
                Some((def, prop)) => column_read(header(i), prop, def, &t.rows, plan.at[i]),
                None => CellRead::Text,
            })
            .collect();
        let col_units: Vec<Option<(String, String)>> = (0..cols.len())
            .map(|i| {
                let (def, prop) = held_property(i)?;
                let unit = column_unit(header(i), prop, def, stated.as_deref())?;
                Some((prop.clone(), unit))
            })
            .collect();
        let taken = plan.entity_columns();
        let relation_cols: Vec<RelationColumns> = plan
            .relations()
            .into_iter()
            .map(|r| {
                RelationColumns::new(
                    self.idx.schema,
                    r,
                    &t.headers,
                    &t.rows,
                    &taken,
                    stated.as_deref(),
                )
            })
            .collect();
        let lists = self.list_columns(t, plan, &left_out);
        let read = TableRead {
            t,
            plan,
            chars,
            reads,
            col_units,
            relation_cols,
            lists,
            left_out,
        };
        match &plan.row_ty {
            Some(ty) => self.entity_rows(name, &read, ty),
            None => self.relation_rows(name, &read),
        }
    }

    /// Notes a total or footnote row, which states no entity and no relation.
    fn leave_out(why: &LeftOut, row: &[Option<Cell>], chars: &[char], left: &mut LeftOutRows) {
        let cells: Vec<&Cell> = row.iter().flatten().collect();
        let place = cells
            .first()
            .map(|c| format!("line {}", line_of(chars, c.char_start)))
            .unwrap_or_default();
        match why {
            LeftOut::Total => left.totals.push(place),
            LeftOut::Footnote(_) => {
                let text = row_prov(chars, &cells).evidence.unwrap_or_default();
                left.footnotes.push((place, text));
            }
        }
    }

    /// One entity per row, with the entities and relations its other columns state.
    fn entity_rows(&mut self, name: &str, read: &TableRead, row_ty: &str) {
        let TableRead {
            t,
            plan,
            chars,
            reads,
            col_units,
            relation_cols,
            lists,
            left_out,
        } = read;
        let cols = &plan.cols;
        let def = self.idx.entity_type(row_ty);
        let keys: Vec<String> = def.map(|d| d.keys.clone()).unwrap_or_default();
        let (mut rows, mut no_entity) = (0usize, 0usize);
        let row_context: ContextUnits = cols
            .iter()
            .zip(col_units)
            .filter(|(c, _)| matches!(c, Col::Prop(_)))
            .filter_map(|(_, u)| u.clone())
            .collect();
        let mut list_cells_split = vec![0usize; cols.len()];
        let mut undecided = vec![0usize; plan.undecided.len()];
        let mut left = LeftOutRows::default();
        for (k, row) in t.rows.iter().enumerate() {
            let cell = |i: usize| row.get(plan.at[i]).and_then(Option::as_ref);
            if let Some(why) = left_out.get(&k) {
                Self::leave_out(why, row, chars, &mut left);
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
                let Some(c) = cell(i) else {
                    // The CSV reader drops an empty field. `minLength` still applies to `""`.
                    let prop = match col {
                        Col::Name => Some("name"),
                        Col::Prop(p) => Some(p.as_str()),
                        _ => None,
                    };
                    if let Some(prop) = prop {
                        if self
                            .idx
                            .blank_min_length_violation(row_ty, prop, &Value::String(String::new()))
                            .is_some()
                        {
                            raw.insert(prop.to_string(), Value::String(String::new()));
                        }
                    }
                    continue;
                };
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
            let mut prov = row_prov(chars, &used);
            if !raw.contains_key("recorded_at") && !raw.contains_key("superseded_at") {
                prov.char_start = Some(anchor.char_start);
                prov.char_end = Some(anchor.char_end);
            }
            let row_id = self.entity_in(row_ty, raw, prov, &row_context);
            rows += 1;
            for (u, n) in plan.undecided.iter().zip(&mut undecided) {
                *n += usize::from(row.get(u.columns.1).is_some_and(Option::is_some));
            }
            let mut ref_entities: Vec<(usize, String, &Cell)> = Vec::new();
            for (i, col) in cols.iter().enumerate() {
                let Col::Entity { ty, rel } = col else {
                    continue;
                };
                let ends = |other: String| match rel {
                    Some((_, false)) => (other, row_id.clone()),
                    _ => (row_id.clone(), other),
                };
                // A list cell (`Alice Kim; Bob Lee`): one entity and one relation per
                // value, each cited at that value. A relation that allows one target per
                // row keeps the first; the schema check holds the others as conflicts.
                if let (Some(sep), Some(c)) = (lists[i], cell(i)) {
                    let pieces = piece_cells(chars, c, sep);
                    if pieces.len() >= 2 {
                        list_cells_split[i] += 1;
                        for p in &pieces {
                            let other = self.named(ty, p);
                            if let Some((rel, _)) = rel {
                                let label = || format!("{} -> {}", anchor.value, p.value);
                                self.relation_of_row(
                                    rel,
                                    ends(other),
                                    cell_prov(p),
                                    relation_cols,
                                    row,
                                    label,
                                );
                            }
                        }
                        continue;
                    }
                }
                let Some((other, c)) = self.referenced(read, row, i, ty) else {
                    continue;
                };
                if let Some((rel, row_is_source)) = rel {
                    let prov = row_prov(chars, &[anchor, c]);
                    let label = || {
                        let (s, d) = if *row_is_source {
                            (anchor, c)
                        } else {
                            (c, anchor)
                        };
                        format!("{} -> {}", s.value, d.value)
                    };
                    self.relation_of_row(rel, ends(other.clone()), prov, relation_cols, row, label);
                }
                ref_entities.push((i, other, c));
            }
            // Emit unambiguous relations between distinct referenced entity types in a wide row.
            for (rel, s, d) in &plan.links {
                let of = |i: &usize| ref_entities.iter().find(|(c, _, _)| c == i);
                let (Some((_, src, sc)), Some((_, dst, dc))) = (of(s), of(d)) else {
                    continue;
                };
                let prov = row_prov(chars, &[sc, dc]);
                let label = || format!("{} -> {}", sc.value, dc.value);
                self.relation_of_row(
                    rel,
                    (src.clone(), dst.clone()),
                    prov,
                    relation_cols,
                    row,
                    label,
                );
            }
        }
        for (i, n) in list_cells_split.iter().enumerate().filter(|(_, n)| **n > 0) {
            debug!(
                row_type = row_ty,
                column = %t.headers.get(plan.at[i]).map(String::as_str).unwrap_or(""),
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
        self.report_undecided(name, t, plan, &undecided);
        info!(
            row_type = row_ty,
            rows,
            total_rows_skipped = left.totals.len(),
            footnote_rows_skipped = left.footnotes.len(),
            columns = ?cols,
            "record table extracted deterministically"
        );
    }

    /// The entity column `i` references in `row`, and the cell that names it. Columns that
    /// describe it (`dept_location`, `student_name`) give its properties; with the key cell
    /// blank, its name stands in.
    ///
    /// The referenced entity is made from the cell even when no row of its own table holds
    /// that key (`C9` in orders, not in customers). This is kept on purpose: the user's
    /// schema declares the relation, so the cell is itself the evidence that the entity
    /// exists (its provenance is that cell, nothing is made up), identity resolution merges
    /// it into the full row when one is read, and it matches `create_missing_refs` (default
    /// true), under which the store creates a referenced row that is missing. The
    /// schema-less table path differs because it infers the join itself: there an unmatched
    /// value only shows the guess may be wrong, so it links nothing and says so in
    /// `meta.warnings` (`table_induce`).
    fn referenced<'r>(
        &mut self,
        read: &TableRead,
        row: &'r [Option<Cell>],
        i: usize,
        ty: &str,
    ) -> Option<(String, &'r Cell)> {
        let (cols, at) = (&read.plan.cols, &read.plan.at);
        let cell = |i: usize| row.get(at[i]).and_then(Option::as_ref);
        // Collect wide-row properties owned by this referenced entity column.
        let mut described: Vec<(&str, &Cell, CellRead)> = Vec::new();
        let mut context = ContextUnits::new();
        for (j, col) in cols.iter().enumerate() {
            let Col::EntityProp { owner_col, prop } = col else {
                continue;
            };
            if *owner_col != i {
                continue;
            }
            if let Some(pc) = cell(j) {
                described.push((prop.as_str(), pc, read.reads[j]));
            }
            if let Some((p, u)) = &read.col_units[j] {
                context.insert(p.clone(), u.clone());
            }
        }
        let name = described.iter().find(|(p, _, _)| *p == "name");
        let (c, keyed) = match (cell(i), name) {
            (Some(c), _) => (c, true),
            (None, Some((_, c, _))) => (*c, false),
            (None, None) => return None,
        };
        if described.is_empty() {
            return Some((self.named(ty, c), c));
        }
        let mut raw = Map::new();
        raw.insert("name".into(), Value::String(c.value.clone()));
        if let Some(k) = self.reference_key(ty).filter(|_| keyed) {
            raw.insert(k, Value::String(c.value.clone()));
        }
        let mut cells: Vec<&Cell> = vec![c];
        for (prop, pc, how) in described {
            raw.insert(prop.to_string(), cell_value(pc, how));
            cells.push(pc);
        }
        let mut prov = cell_prov(c);
        prov.evidence = row_prov(read.chars, &cells).evidence;
        Some((self.entity_in(ty, raw, prov, &context), c))
    }

    /// A junction table: the entities each row's key columns name, and one relation per
    /// link between them, with the row as its evidence. A key repeats on many rows, so each
    /// entity is built once and later rows only add where they name it.
    fn relation_rows(&mut self, name: &str, read: &TableRead) {
        let TableRead {
            t,
            plan,
            chars,
            relation_cols,
            lists,
            left_out,
            ..
        } = read;
        let cols = &plan.cols;
        let ends: Vec<(usize, &str, bool)> = cols
            .iter()
            .enumerate()
            .filter_map(|(i, c)| match c {
                Col::Entity { ty, .. } => {
                    let described = cols
                        .iter()
                        .any(|c| matches!(c, Col::EntityProp { owner_col, .. } if *owner_col == i));
                    Some((i, ty.as_str(), described))
                }
                _ => None,
            })
            .collect();
        let mut made: HashMap<(&str, &str), usize> = HashMap::new();
        let mut undecided = vec![0usize; plan.undecided.len()];
        let (mut rows, mut one_end, mut list_pairs) = (0usize, 0usize, 0usize);
        let before = self.out.relations.len();
        let mut left = LeftOutRows::default();
        for (k, row) in t.rows.iter().enumerate() {
            if let Some(why) = left_out.get(&k) {
                Self::leave_out(why, row, chars, &mut left);
                continue;
            }
            if row.iter().flatten().all(|c| c.value.trim().is_empty()) {
                continue;
            }
            rows += 1;
            // Per end: the entities its cell names, each with its place.
            let mut named: Vec<(usize, Vec<(String, Cell)>)> = Vec::with_capacity(ends.len());
            for &(i, ty, described) in &ends {
                if described {
                    if let Some((id, c)) = self.referenced(read, row, i, ty) {
                        named.push((i, vec![(id, c.clone())]));
                    }
                    continue;
                }
                let Some(c) = row.get(plan.at[i]).and_then(Option::as_ref) else {
                    continue;
                };
                let pieces = lists[i]
                    .map(|sep| piece_cells(chars, c, sep))
                    .filter(|p| p.len() >= 2);
                let Some(pieces) = pieces else {
                    let id = match made.get(&(ty, c.value.as_str())) {
                        Some(&e) => {
                            let e = &mut self.out.entities[e];
                            e.provenance.push(cell_prov(c));
                            e.id.clone()
                        }
                        None => {
                            made.insert((ty, c.value.as_str()), self.out.entities.len());
                            self.named(ty, c)
                        }
                    };
                    named.push((i, vec![(id, c.clone())]));
                    continue;
                };
                let values = pieces
                    .into_iter()
                    .map(|p| (self.named(ty, &p), p))
                    .collect();
                named.push((i, values));
            }
            let of = |i: usize| named.iter().find(|(c, _)| *c == i).map(|(_, v)| v);
            for (u, n) in plan.undecided.iter().zip(&mut undecided) {
                let first = u.columns.0.is_none_or(|a| of(a).is_some());
                *n += usize::from(first && of(u.columns.1).is_some());
            }
            let mut missing = !plan.links.is_empty();
            for (rel, s, d) in &plan.links {
                let (Some(src), Some(dst)) = (of(*s), of(*d)) else {
                    continue;
                };
                missing = false;
                // `S1; S2` beside `C1; C2` does not say who takes what.
                if src.len() > 1 && dst.len() > 1 {
                    list_pairs += 1;
                    continue;
                }
                for (sid, sc) in src {
                    for (did, dc) in dst {
                        let stated = relation_cols.iter().find(|c| c.rel == *rel);
                        let mut cells: Vec<&Cell> = vec![sc, dc];
                        cells.extend(
                            stated
                                .into_iter()
                                .flat_map(RelationColumns::columns)
                                .filter_map(|c| row.get(c)?.as_ref()),
                        );
                        let prov = row_prov(chars, &cells);
                        let label = || format!("{} -> {}", sc.value, dc.value);
                        self.relation_of_row(
                            rel,
                            (sid.clone(), did.clone()),
                            prov,
                            relation_cols,
                            row,
                            label,
                        );
                    }
                }
            }
            if missing && !named.is_empty() {
                one_end += 1;
            }
        }
        if let Some(w) = left.warning(name) {
            self.out.warnings.push(w);
        }
        let names: Vec<String> = plan.links.iter().map(|(r, _, _)| r.clone()).collect();
        for (n, what) in [
            (one_end, "name only one end of"),
            (list_pairs, "list several values at both ends of"),
        ] {
            if n > 0 {
                let w = format!(
                    "table \"{name}\": {n} of {rows} rows {what} {}, so they made no relation",
                    names.join(" or ")
                );
                warn!(table = %name, rows, count = n, "{w}");
                self.out.warnings.push(w);
            }
        }
        self.report_undecided(name, t, plan, &undecided);
        info!(
            table = %name,
            rows,
            relations = self.out.relations.len() - before,
            relation_types = ?names,
            rows_with_one_end = one_end,
            total_rows_skipped = left.totals.len(),
            columns = ?cols,
            "junction table extracted deterministically"
        );
    }

    /// Names the relations that fit where none was picked, with the rows it left out.
    fn report_undecided(&mut self, name: &str, t: &Table, plan: &ColumnPlan, rows: &[usize]) {
        for (u, n) in plan.undecided.iter().zip(rows).filter(|(_, n)| **n > 0) {
            let w = u.warning(name, &t.headers, *n);
            warn!(table = %name, rows = n, candidates = ?u.relations, "{w}");
            self.out.warnings.push(w);
        }
    }

    /// Per column: the separator its cells write several entities with. A column of
    /// entities is split when the relation it stands for names a `separator`, or when its
    /// values prove a list ([`list_cells::column_separator`]); never when other columns
    /// describe its entity (a wide row describes one entity per cell).
    fn list_columns(
        &self,
        t: &Table,
        plan: &ColumnPlan,
        left_out: &BTreeMap<usize, LeftOut>,
    ) -> Vec<Option<Separator>> {
        let cols = &plan.cols;
        cols.iter()
            .enumerate()
            .map(|(i, col)| {
                let Col::Entity { rel, .. } = col else {
                    return None;
                };
                let at = plan.at[i];
                let header = t.headers.get(at).map(String::as_str).unwrap_or("");
                let described = cols
                    .iter()
                    .any(|c| matches!(c, Col::EntityProp { owner_col, .. } if *owner_col == i));
                if described {
                    debug!(column = %header, "entity column described by other columns; cells not split");
                    return None;
                }
                let linked = plan
                    .links
                    .iter()
                    .find(|(_, s, t)| plan.row_ty.is_none() && (*s == i || *t == i));
                let declared = rel
                    .as_ref()
                    .map(|(r, _)| r)
                    .or(linked.map(|(r, _, _)| r))
                    .and_then(|r| self.idx.relation_type(r))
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
                    .filter_map(|(_, r)| r.get(at)?.as_ref())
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
                    } else if map_columns(schema, &first_texts, &[], None).is_none()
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
    source: Source,
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    idx: &SchemaIndex,
    mode: SchemaMode,
    columns: Option<&Columns>,
) -> Option<TableFacts> {
    let (tables, mut prose) = parse_tables(text, mime, schema, columns)?;
    let chars: Vec<char> = text.chars().collect();
    let titles = table_titles(source, &chars, &tables);
    let plans: Vec<Option<ColumnPlan>> = tables
        .iter()
        .zip(&titles)
        .map(|((t, _), title)| map_columns(schema, &t.headers, &t.rows, Some(title)))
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
            Some(plan) => {
                let name = table_name(source, k, tables.len() > 1);
                b.record_table(&name, t, plan, &chars, title_unit.as_deref());
                b.out.tables_mapped += 1;
                // Strict mode leaves these columns out; other modes keep them as
                // undeclared properties of the row's entity, which a junction table lacks.
                if mode == SchemaMode::Strict || plan.row_ty.is_none() {
                    for w in &plan.warnings {
                        warn!(row_type = plan.row_ty.as_deref().unwrap_or("none"), "{w}");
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

/// What each table is called, which picks between relations that fit it equally: the file,
/// and the heading or the array's key right above the table.
fn table_titles(source: Source, chars: &[char], tables: &[(Table, TableSpans)]) -> Vec<String> {
    let file = source
        .file
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(source.file);
    let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
    let stem = match source.table {
        Some(t) => format!("{stem} {t}"),
        None => stem.to_string(),
    };
    let mut from = 0usize;
    tables
        .iter()
        .map(|(t, spans)| {
            let start = spans.first().map_or_else(|| table_span(t).0, |s| s.0);
            let above = heading_above(chars, from, start);
            from = from.max(spans.last().map_or_else(|| table_span(t).1, |s| s.1));
            match above {
                // Tables with one set of headers are read as one: a heading names one part.
                Some(h) if spans.len() <= 1 => format!("{stem} {h}"),
                _ => stem.to_string(),
            }
        })
        .collect()
}

/// The last heading (`## Enrollments`) in `chars[from..to]`, of its last 2,000 chars.
fn heading_above(chars: &[char], from: usize, to: usize) -> Option<String> {
    const REACH: usize = 2_000;
    let to = to.min(chars.len());
    let from = from.max(to.saturating_sub(REACH)).min(to);
    let above: String = chars[from..to].iter().collect();
    above
        .lines()
        .rev()
        .find_map(|l| l.trim().strip_prefix('#'))
        .map(|h| h.trim_matches(['#', ' ']).to_string())
}

/// True when `text` holds a table this module reads: a record table, a junction table or a
/// pivot table. With a model at hand (`offline` false), a junction table whose relation the
/// schema leaves open is the model's to settle.
pub fn applies(
    source: Source,
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    columns: Option<&Columns>,
    offline: bool,
) -> bool {
    let Some((tables, _)) = parse_tables(text, mime, schema, columns) else {
        return false;
    };
    let chars: Vec<char> = if tables.len() > 1 || text.contains('#') {
        text.chars().collect()
    } else {
        Vec::new()
    };
    let titles = table_titles(source, &chars, &tables);
    tables.iter().zip(&titles).any(|((t, _), title)| {
        map_columns(schema, &t.headers, &t.rows, Some(title))
            .is_some_and(|p| offline || !p.needs_model())
            || is_pivot(t)
    })
}

/// Warnings for the tables of `input` no row of which became an entity or a relation under
/// the caller's schema, with the count of their rows. Runs when every fact of the input is
/// in `ir`. A table with a fact, or a held fact, in its range is not one, and neither is a
/// table whose headers name a type while the input has facts: a fact an earlier table
/// states too keeps that table's place only.
pub(crate) fn unread_tables(file: &str, input: &PreprocessedInput, ir: &OntologyIR) -> Vec<String> {
    let any_fact = !ir.entities.is_empty() || !ir.relations.is_empty();
    // Text with one table, which has facts: there is nothing to look for.
    if any_fact
        && matches!(
            input.detected_mime.as_str(),
            "text/csv" | "text/tab-separated-values"
        )
    {
        return Vec::new();
    }
    let provs = ir
        .entities
        .iter()
        .flat_map(|e| &e.provenance)
        .chain(ir.relations.iter().flat_map(|r| &r.provenance))
        .chain(ir.held.iter().filter_map(|h| h.provenance.as_ref()));
    let mut spans: Vec<(usize, usize)> = provs
        .filter_map(|p| Some((p.char_start?, p.char_end?)))
        .collect();
    // A fact without a place could stand in any table.
    if any_fact && spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable();
    let mut out = Vec::new();
    if input.chunks.iter().all(|c| c.modality != Modality::Text) {
        return out;
    }
    let text = borrow_full_text(input);
    // One YAML sequence is one table. Parsing it again builds a serde_yaml document
    // and a `Vec<char>` of the whole file on top of the facts already in `ir`. A fact
    // inside that sequence means the table was read, so there is nothing to report.
    if any_fact && one_yaml_sequence(input.detected_mime.as_str(), &text) {
        let base = text_base(input);
        let to = base + text.chars().count();
        let next = spans.partition_point(|(s, _)| *s < base);
        if spans.get(next).is_some_and(|(s, _)| *s < to) {
            return out;
        }
    }
    let parsed = parse_tables(
        &text,
        &input.detected_mime,
        &ir.schema,
        input.columns.as_deref(),
    );
    let Some((tables, _)) = parsed else {
        return out;
    };
    let base = text_base(input);
    let many = tables.len() > 1;
    for (k, (t, _)) in tables.iter().enumerate() {
        let rows = t
            .rows
            .iter()
            .filter(|r| r.iter().flatten().any(|c| !c.value.trim().is_empty()))
            .count();
        let (from, to) = table_span(t);
        let (from, to) = (from + base, to + base);
        // Spans are short (a cell, a row): the ones that start inside are enough.
        let next = spans.partition_point(|(s, _)| *s < from);
        let touched = spans.get(next).is_some_and(|(s, _)| *s < to);
        if rows == 0 || touched {
            continue;
        }
        if any_fact && names_a_type(&ir.schema, t) {
            continue;
        }
        if every_column_reported(ir, t) {
            debug!(
                rows,
                "table has no entity or relation; each of its columns is reported"
            );
            continue;
        }
        let name = table_name(Source::of(file, input), k, many);
        let w = format!("table \"{name}\": {rows} of {rows} rows produced no entity or relation");
        warn!(table = %name, rows, "{w}");
        out.push(w);
    }
    out
}

/// A YAML document that is one sequence of records (`- key: value`), not a mapping
/// of several arrays and not several documents. `mime` must already say YAML, so a
/// Markdown list is not treated as one.
fn one_yaml_sequence(mime: &str, text: &str) -> bool {
    let mime = mime.to_ascii_lowercase();
    if !(mime.contains("yaml") || mime.contains("yml")) {
        return false;
    }
    let mut seen_item = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "---" || trimmed == "..." {
            if seen_item {
                return false;
            }
            continue;
        }
        if line.starts_with("- ") || line.starts_with("-\t") || trimmed == "-" {
            seen_item = true;
            continue;
        }
        if seen_item && (line.starts_with(' ') || line.starts_with('\t')) {
            continue;
        }
        return false;
    }
    seen_item
}

/// Where [`borrow_full_text`] starts in the input's chars.
pub(crate) fn text_base(input: &PreprocessedInput) -> usize {
    match input.chunks.as_slice() {
        [only] => only.provenance.char_start.unwrap_or(0),
        _ => 0,
    }
}

/// True when `t` is about nothing the schema describes and the warnings say so already:
/// each column has its own `matches nothing` line and none is a type's key.
fn every_column_reported(ir: &OntologyIR, t: &Table) -> bool {
    t.headers.iter().all(|h| {
        let line = header_match::unmatched_warning(h);
        header_match::junction::key_types(&ir.schema, h).is_empty()
            && (h.trim().is_empty() || ir.meta.warnings.iter().any(|w| w.starts_with(&line)))
    })
}

/// True when some column of `t` could name an entity of the schema.
fn names_a_type(schema: &OntologySchema, t: &Table) -> bool {
    let plan = header_match::plan(schema, &t.headers, &t.rows);
    plan.row_type.is_some()
        || plan.junction.is_some()
        || is_pivot(t)
        || t.headers
            .iter()
            .any(|h| header_match::junction::named_type(schema, h).is_some())
}

/// What a table's input is called: its file, and the sheet or title that names the table.
#[derive(Debug, Clone, Copy)]
pub struct Source<'a> {
    file: &'a str,
    table: Option<&'a str>,
}

impl<'a> Source<'a> {
    pub fn of(file: &'a str, input: &'a PreprocessedInput) -> Self {
        Self {
            file,
            table: input.table_name.as_deref(),
        }
    }
}

/// What warnings call the `k`th table of `source`: `orders.csv`, `notes.md #2`,
/// `school.xlsx, enrollments`.
fn table_name(source: Source, k: usize, many: bool) -> String {
    match (many, source.table) {
        (true, _) => format!("{} #{}", source.file, k + 1),
        (false, Some(t)) => format!("{}, {t}", source.file),
        (false, None) => source.file.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str) -> Source<'_> {
        Source {
            file: name,
            table: None,
        }
    }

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
            file("contracts.pdf"),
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
            file("t.csv"),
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
