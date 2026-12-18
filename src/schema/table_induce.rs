//! Deterministic schema induction for tables, with zero model calls.
//!
//! CSV/TSV, spreadsheet sheets (XLSX, XLS, ODS), Parquet, JSON arrays, JSONL, YAML, XML
//! records, HTML and Markdown tables become a schema and its facts the way a SQLite
//! database does: one entity type per table (named after its name column or the table),
//! typed properties, a key, repeated short values (`organization`) as their own entities,
//! foreign keys between tables (`orders.customer_id` -> `customers.csv`) as relations, and
//! a column naming another row of its own table (`parent_id`, `manager_id`) as a relation
//! from the row type to itself.
//! Every strategy reaches it through [`induce_parts`]; the engine calls it when there is
//! no schema and no model (offline, or the model call failed). Nested documents (an
//! object inside a row, a root object, XML elements inside elements) go to
//! [`super::tree_induce`] instead, which reads them whole.
//!
//! Rows are streamed twice (a bounded profile sample, then emission), so no copy of the
//! whole table is kept besides the facts themselves. Output order and ids depend on the
//! input only, so the same input gives byte-identical results.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use serde_json::Value;
use tracing::{debug, info, warn};

use crate::ir::{
    stable_entity_id, stable_relation_id, DocLocator, Entity, Modality, Provenance, Relation,
};
use crate::ontologybench::lake::RawTable;
use crate::ontologybench::profile::{self, compact, Datatype, TableProfile};
use crate::pipeline::grounded_v2::csv::{self as csvp, CsvRows, TableNotes};
use crate::pipeline::grounded_v2::structured::{Cell, Table};
use crate::pipeline::grounded_v2::table_shape;
use crate::pipeline::grounded_v3::structured_ext;
use crate::preprocess::datafile::{Column, Columns};
use crate::preprocess::{CellCopy, LocatedInput, LocatorMap, Prebuilt};
use crate::schema::list_cells::{self, Separator};
use crate::schema::table_rows::{self, LeftOut, LeftOutRows, NumberFormat, RowScan};
use crate::schema::{EntityTypeDef, OntologySchema, PropertyDef, RelationTypeDef};

/// Most entity types one induction makes; further repeated-value columns stay properties.
pub const MAX_ENTITY_TYPES: usize = 32;
/// Most repeated-value columns of one table that become their own entity type.
pub const MAX_DIMENSIONS_PER_TABLE: usize = 8;
/// Rows profiled per table for types, keys and joins.
const PROFILE_ROWS: usize = 10_000;
/// A repeated-value column with more distinct values than this is not a dimension.
const MAX_DIMENSION_VALUES: usize = 1_000;
/// Longest value, in characters and words, of a dimension column (longer is free text).
const MAX_DIMENSION_CHARS: usize = 60;
const MAX_DIMENSION_WORDS: usize = 6;
/// Longest value of a column that names its rows.
const MAX_NAME_CHARS: usize = 120;
/// Longest source slice quoted as a relation's evidence; longer quotes only the link cell.
const MAX_RELATION_QUOTE: usize = 300;
/// Characters between two checkpoints of [`TextIndex`].
const INDEX_STEP: usize = 512;
/// Rows looked at to find a table's group columns.
const GROUP_SAMPLE_ROWS: usize = 1_000;

/// Headers that say "this is the row's name" without naming what the row is.
const GENERIC_HEADERS: &[&str] = &["id", "key", "value", "item", "entry", "record", "row"];
/// "Name" in other languages: the column names its rows, the table names their type.
const NAME_HEADERS: &[&str] = &[
    "이름", "성명", "名前", "氏名", "姓名", "名称", "名字", "nombre", "nom", "nome", "имя",
];

/// How a table's rows are read.
enum Body {
    /// A declared CSV/TSV, streamed again for each pass.
    Csv,
    /// Any other table, parsed once.
    Parsed(Table),
}

/// One table of one input part.
struct Source<'a> {
    text: Cow<'a, str>,
    /// Table name: sheet, file stem or the upload's name.
    name: String,
    file: Option<String>,
    locator: Option<&'a LocatorMap>,
    headers: Vec<String>,
    body: Body,
    /// The unit a title row states (`(단위: 천원)`), for the table's number columns.
    unit: Option<String>,
    /// Char offset and 0-based line of `text` in the document it was carved out of
    /// (0 for a whole part), so facts cite the document's own positions.
    char_base: usize,
    line_base: usize,
    /// Cells the converter filled from a merged cell, by the document's lines.
    copies: &'a [CellCopy],
    /// Leading columns whose blank cells take the group value above them.
    groups: Vec<usize>,
    /// What a statistics or GIS file says of each column (by column index): its
    /// variable label, value labels, or that the reader computed it.
    info: Vec<Option<&'a Column>>,
}

/// Repairs each row of a table as it is read: a cell the converter copied from a merged
/// cell, and a blank cell of a group column, become the cell they repeat, with its
/// place, so a fact cites where the value is written. `filled` marks those cells.
struct RowShaper<'s> {
    copies: &'s [CellCopy],
    groups: &'s [usize],
    line_base: usize,
    idx: Option<TextIndex<'s>>,
    prev: Vec<Option<Cell>>,
    /// The last value written in each group column.
    last: Vec<Option<Cell>>,
    filled: Vec<bool>,
    filled_cells: usize,
    copied_cells: usize,
}

impl<'s> RowShaper<'s> {
    fn new(src: &'s Source<'_>) -> Self {
        let copies = src.copies;
        RowShaper {
            copies,
            groups: &src.groups,
            line_base: src.line_base,
            idx: (!copies.is_empty()).then(|| TextIndex::new(&src.text)),
            prev: Vec::new(),
            last: Vec::new(),
            filled: Vec::new(),
            filled_cells: 0,
            copied_cells: 0,
        }
    }

    /// True when no row needs a repair.
    fn idle(&self) -> bool {
        self.copies.is_empty() && self.groups.is_empty()
    }

    fn shape(&mut self, row: &mut [Option<Cell>]) {
        self.filled.clear();
        self.filled.resize(row.len(), false);
        if let Some(idx) = &self.idx {
            let start = row.iter().flatten().map(|c| c.char_start).min();
            if let Some(start) = start {
                let line = idx.locate(start).1 + self.line_base;
                let from = self.copies.partition_point(|c| c.line < line);
                for copy in self.copies[from..].iter().take_while(|c| c.line == line) {
                    let c = copy.col;
                    let origin = if copy.above {
                        self.prev.get(c).cloned().flatten()
                    } else {
                        c.checked_sub(1).and_then(|l| row.get(l).cloned().flatten())
                    };
                    if let (Some(o), Some(slot)) = (origin, row.get_mut(c)) {
                        *slot = Some(o);
                        self.filled[c] = true;
                        self.copied_cells += 1;
                    }
                }
            }
        }
        for (k, &c) in self.groups.iter().enumerate() {
            let Some(slot) = row.get_mut(c) else { continue };
            if self.last.len() <= c {
                self.last.resize(c + 1, None);
            }
            match slot {
                None => {
                    if let Some(v) = self.last[c].clone() {
                        *slot = Some(v);
                        self.filled[c] = true;
                        self.filled_cells += 1;
                    }
                }
                Some(v) => {
                    if !self.filled[c] {
                        // A new group: the groups under it start again.
                        for &d in &self.groups[k + 1..] {
                            if let Some(l) = self.last.get_mut(d) {
                                *l = None;
                            }
                        }
                    }
                    self.last[c] = Some(v.clone());
                }
            }
        }
        if self.idx.is_some() {
            self.prev.clear();
            self.prev.extend_from_slice(row);
        }
    }
}

/// One table read from a part: headers, rows and the unit its title states.
type ReadTable = (Vec<String>, Body, Option<String>);

/// What reading a part's tables gives: its headers and rows, or `None` when the part
/// is not table-only (prose, prose beside a table, or a nested document the table
/// parsers would read only in part, which [`super::tree_induce`] reads whole).
fn read_tables(text: &str, mime: &str) -> Option<Vec<ReadTable>> {
    if csvp::is_declared(mime) {
        let rows = CsvRows::open(text)?;
        let unit = rows.titles.iter().find_map(|t| table_rows::stated_unit(t));
        return Some(vec![(rows.headers, Body::Csv, unit)]);
    }
    let tables = read_parsed_tables(text, mime);
    if super::tree_induce::tree_given(text, mime, || tables.is_some()) {
        return None;
    }
    tables
}

fn read_parsed_tables(text: &str, mime: &str) -> Option<Vec<ReadTable>> {
    let parsed = structured_ext::detect_and_parse_extended(text, mime)?;
    let prose = parsed.prose.iter().any(|&(s, e)| {
        text.chars()
            .skip(s)
            .take(e.saturating_sub(s))
            .any(|c| !c.is_whitespace())
    });
    if prose {
        return None;
    }
    let tables: Vec<ReadTable> = parsed
        .tables
        .into_iter()
        .filter(|t| !t.headers.is_empty())
        .map(|t| (t.headers.clone(), Body::Parsed(t), None))
        .collect();
    (!tables.is_empty()).then_some(tables)
}

/// True when the table parsers read `text` as tables, nested or not.
pub(crate) fn reads_as_tables(text: &str, mime: &str) -> bool {
    csvp::is_declared(mime) || read_parsed_tables(text, mime).is_some()
}

/// True when `text` (of MIME type `mime`) is one or more tables and nothing else.
pub fn is_table_text(text: &str, mime: &str) -> bool {
    read_tables(text, mime).is_some()
}

/// True when the part is a text part holding only tables.
pub fn is_table_part(part: &LocatedInput) -> bool {
    part.prebuilt.is_none()
        && part.input.modality == Modality::Text
        && is_table_text(
            &crate::pipeline::grounded_v5::borrow_full_text(&part.input),
            &part.input.detected_mime,
        )
}

/// True when every part is a table, a nested document (JSON, YAML, TOML, XML), facts
/// already read, or a picture (skipped without a model), and at least one is a table or
/// a nested document: the input can be read without a model.
pub fn table_only(parts: &[LocatedInput]) -> bool {
    let mut tables = 0usize;
    for p in parts {
        if p.prebuilt.is_some() || p.input.modality == Modality::Image {
            continue;
        }
        if !reads_offline(p) {
            return false;
        }
        tables += 1;
    }
    tables > 0
}

/// True when the part is read without a model: facts already read, a picture (skipped),
/// a table or a nested document. Anything else is prose that needs a model or a schema.
pub fn reads_offline(p: &LocatedInput) -> bool {
    p.prebuilt.is_some()
        || p.input.modality == Modality::Image
        || is_table_part(p)
        || super::tree_induce::is_tree_part(p)
}

/// Each header's column metadata, by column index.
fn column_info<'a>(cols: Option<&'a Columns>, headers: &[String]) -> Vec<Option<&'a Column>> {
    match cols {
        Some(c) => headers.iter().map(|h| c.get(h)).collect(),
        None => Vec::new(),
    }
}

/// Lower-case file stem: `data/Team Members.csv` -> `Team Members`; a compression
/// extension goes too (`t.csv.gz` -> `t`), so a compressed table is named like the plain one.
fn stem(name: &str) -> &str {
    let file = base_name(name);
    file.rsplit_once('.').map_or(file, |(s, _)| s)
}

/// The file name without folders or a compression extension: `data/t.csv.gz` -> `t.csv`.
pub(crate) fn base_name(name: &str) -> &str {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    #[cfg(feature = "documents")]
    let file = oa_convert::compressed::inner_name(file).unwrap_or(file);
    file
}

/// Reads every table part of `parts` without a model and puts the facts, with the
/// induced schema, on the first table part; the other table parts are removed. A nested
/// document (JSON, YAML, TOML, XML) keeps its own part and gets its own facts and schema
/// ([`super::tree_induce`]). `upload` names the upload (its stem names a table that has
/// no name column). `note`, when set, is added to the result's warnings. Returns false
/// when no part is a table or a nested document.
pub fn induce_parts(parts: &mut Vec<LocatedInput>, upload: &str, note: Option<String>) -> bool {
    let tree_idx: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| super::tree_induce::is_tree_part(p))
        .map(|(i, _)| i)
        .collect();
    for &i in &tree_idx {
        super::tree_induce::induce_part(&mut parts[i], upload);
    }
    let table_idx: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| is_table_part(p))
        .map(|(i, _)| i)
        .collect();
    let Some(&first) = table_idx.first() else {
        if let (Some(n), Some(&i)) = (note, tree_idx.first()) {
            if let Some(p) = parts[i].prebuilt.as_mut() {
                p.notes.insert(0, n);
            }
        }
        return !tree_idx.is_empty();
    };
    let mut prebuilt = {
        let mut sources: Vec<Source<'_>> = Vec::new();
        for &i in &table_idx {
            let p = &parts[i];
            let text = crate::pipeline::grounded_v5::borrow_full_text(&p.input);
            let sheet = p
                .locator
                .as_ref()
                .and_then(|m| m.spans.first())
                .and_then(|(_, _, l)| l.sheet.clone());
            let carved = p.carved.as_ref();
            let base = match (&sheet, carved.and_then(|c| c.name.as_ref()), &p.file) {
                (Some(s), _, _) => s.clone(),
                (None, Some(n), _) => n.clone(),
                (None, None, Some(f)) => stem(f).to_string(),
                (None, None, None) => stem(upload).to_string(),
            };
            // Tables carved out of one document are each a type of their own, never
            // merged by a shared title or file name: `Staff`, `Staff 2`.
            let base = if carved.is_some() {
                let mut name = base.clone();
                let mut n = 2;
                while sources.iter().any(|s| s.name == name) {
                    name = format!("{base} {n}");
                    n += 1;
                }
                name
            } else {
                base
            };
            let (char_base, line_base) = carved.map_or((0, 0), |c| (c.char_base, c.line_base));
            let Some(tables) = read_tables(&text, &p.input.detected_mime) else {
                continue;
            };
            let n_tables = tables.len();
            let many = n_tables > 1;
            // Tables borrow the part's text; text joined from overlapping chunks is
            // copied for all but the last table, which takes it.
            let mut text = Some(text);
            for (k, (headers, body, unit)) in tables.into_iter().enumerate() {
                let text = match text.as_ref() {
                    Some(Cow::Borrowed(s)) => Cow::Borrowed(*s),
                    Some(Cow::Owned(_)) if k + 1 == n_tables => text.take().unwrap_or_default(),
                    Some(Cow::Owned(o)) => Cow::Owned(o.clone()),
                    None => Cow::Borrowed(""),
                };
                sources.push(Source {
                    text,
                    name: if many && k > 0 {
                        format!("{base} {}", k + 1)
                    } else {
                        base.clone()
                    },
                    file: p.file.clone(),
                    locator: p.locator.as_ref(),
                    headers,
                    body,
                    unit,
                    char_base,
                    line_base,
                    copies: &p.copies,
                    groups: Vec::new(),
                    info: Vec::new(),
                });
                let src = sources.last_mut().unwrap();
                src.info = column_info(p.input.columns.as_deref(), &src.headers);
                // Rows read from records (dBase, SPSS, Stata): a blank cell is a missing
                // value, never a group cell to fill down.
                if !p.locator.as_ref().is_some_and(|m| !m.records.is_empty()) {
                    src.find_groups();
                }
            }
        }
        induce(&sources)
    };
    if let Some(n) = note {
        prebuilt.notes.insert(0, n);
    }
    // Facts carry their own locators and files now; the merged part maps nothing.
    let (mut moved_warnings, mut moved_notes) = (Vec::new(), Vec::new());
    for &i in table_idx.iter().skip(1) {
        moved_warnings.append(&mut parts[i].warnings);
        moved_notes.append(&mut parts[i].notes);
    }
    {
        let head = &mut parts[first];
        head.prebuilt = Some(prebuilt);
        head.locator = None;
        head.file = None;
        head.warnings.append(&mut moved_warnings);
        head.notes.append(&mut moved_notes);
    }
    let drop: HashSet<usize> = table_idx.into_iter().skip(1).collect();
    let mut i = 0usize;
    parts.retain(|_| {
        let keep = !drop.contains(&i);
        i += 1;
        keep
    });
    true
}

// ---------------------------------------------------------------------------------------
// Text positions
// ---------------------------------------------------------------------------------------

/// Byte offset and line of every [`INDEX_STEP`]th character, so a char offset maps to
/// bytes and a line in at most `INDEX_STEP` steps without a copy of the text.
struct TextIndex<'t> {
    text: &'t str,
    marks: Vec<(usize, usize)>,
}

impl<'t> TextIndex<'t> {
    fn new(text: &'t str) -> Self {
        let mut marks = Vec::with_capacity(text.len() / INDEX_STEP + 1);
        let mut line = 0usize;
        for (n, (b, c)) in text.char_indices().enumerate() {
            if n % INDEX_STEP == 0 {
                marks.push((b, line));
            }
            if c == '\n' {
                line += 1;
            }
        }
        if marks.is_empty() {
            marks.push((0, 0));
        }
        TextIndex { text, marks }
    }

    /// Byte offset and 0-based line of char offset `ch`.
    fn locate(&self, ch: usize) -> (usize, usize) {
        let k = (ch / INDEX_STEP).min(self.marks.len() - 1);
        let (mut b, mut line) = self.marks[k];
        for (at, c) in (k * INDEX_STEP..).zip(self.text[b..].chars()) {
            if at >= ch {
                break;
            }
            if c == '\n' {
                line += 1;
            }
            b += c.len_utf8();
        }
        (b, line)
    }

    /// The source text between two char offsets.
    fn slice(&self, start: usize, end: usize) -> &'t str {
        let (bs, _) = self.locate(start);
        let mut be = bs;
        for c in self.text[bs..].chars().take(end.saturating_sub(start)) {
            be += c.len_utf8();
        }
        &self.text[bs..be]
    }
}

/// Which CSV record of `text` char `ch` is in, and how many records `text` holds: a line
/// break inside a quoted cell does not end a record.
fn record_of(text: &str, ch: usize) -> Option<(usize, usize)> {
    let (mut record, mut quoted, mut at) = (0usize, false, None);
    for (k, c) in text.chars().enumerate() {
        if k == ch {
            at = Some(record);
        }
        match c {
            '"' => quoted = !quoted,
            '\n' if !quoted => record += 1,
            _ => {}
        }
    }
    Some((at?, record + 1))
}

/// `C` -> 3, `AA` -> 27.
fn col_number(letters: &str) -> Option<u32> {
    let mut n = 0u32;
    for c in letters.chars() {
        if !c.is_ascii_alphabetic() {
            return None;
        }
        n = n.checked_mul(26)? + (c.to_ascii_uppercase() as u32 - 'A' as u32 + 1);
    }
    (n > 0).then_some(n)
}

fn col_letters(mut n: u32) -> String {
    let mut out = Vec::new();
    while n > 0 {
        let r = (n - 1) % 26;
        out.push((b'A' + r as u8) as char);
        n = (n - 1) / 26;
    }
    out.iter().rev().collect()
}

/// `B7` -> (2, 7).
fn parse_cell(s: &str) -> Option<(u32, u32)> {
    let split = s.find(|c: char| c.is_ascii_digit())?;
    let (l, d) = s.split_at(split);
    Some((col_number(l)?, d.parse().ok()?))
}

impl Source<'_> {
    /// About how many rows the table has (at least as many as it has, for a CSV whose
    /// quoted cells span lines), to size the fact lists once instead of growing them.
    fn row_hint(&self) -> usize {
        match &self.body {
            Body::Csv => self.text.bytes().filter(|&b| b == b'\n').count() + 1,
            Body::Parsed(t) => t.rows.len(),
        }
    }

    /// Streams the rows, merged and group cells repaired ([`RowShaper`]); `f` gets each
    /// row and which of its cells repeat another one, and returns false to stop. Returns
    /// the table's repair warning.
    fn each_row(&self, mut f: impl FnMut(&[Option<Cell>], &[bool]) -> bool) -> Option<String> {
        let mut shaper = RowShaper::new(self);
        let mut notes = match &self.body {
            Body::Csv => {
                let mut rows = CsvRows::open(&self.text)?;
                let mut row = Vec::with_capacity(rows.headers.len());
                while rows.next_row(&mut row) {
                    shaper.shape(&mut row);
                    if !f(&row, &shaper.filled) {
                        return None;
                    }
                }
                rows.notes
            }
            Body::Parsed(t) => {
                let mut row = Vec::new();
                for r in &t.rows {
                    let go = if shaper.idle() {
                        f(r, &[])
                    } else {
                        row.clone_from(r);
                        shaper.shape(&mut row);
                        f(&row, &shaper.filled)
                    };
                    if !go {
                        return None;
                    }
                }
                TableNotes {
                    header_rows: t.header_rows,
                    ..TableNotes::default()
                }
            }
        };
        notes.filled_cells = shaper.filled_cells;
        if shaper.filled_cells + shaper.copied_cells > 0 || notes.header_rows > 0 {
            info!(
                table = %self.name,
                header_rows = notes.header_rows,
                group_cells_filled = shaper.filled_cells,
                merged_cells_cited = shaper.copied_cells,
                "table shape repaired"
            );
        }
        notes.warning()
    }

    /// A cell's value as read: the label of a coded cell of a labelled column, else the
    /// cell as written.
    fn read<'c>(&'c self, col: usize, cell: &'c str) -> &'c str {
        match self.info.get(col).copied().flatten() {
            Some(c) => c.label_of(cell).unwrap_or(cell),
            None => cell,
        }
    }

    /// True for a column the reader computed (a shape's type, bbox or point), and for
    /// a column of value labels: neither is split into list values; a computed one is
    /// no entity type nor the row's name either.
    fn plain(&self, col: usize) -> bool {
        self.info
            .get(col)
            .copied()
            .flatten()
            .is_some_and(|c| c.plain)
    }

    fn labelled(&self, col: usize) -> bool {
        self.info
            .get(col)
            .copied()
            .flatten()
            .is_some_and(|c| !c.values.is_empty())
    }

    /// Finds the group columns ([`table_shape::group_columns`]) in the first
    /// [`GROUP_SAMPLE_ROWS`] rows, whole tables and streamed ones alike.
    fn find_groups(&mut self) {
        let width = self.headers.len();
        let values = |r: &[Option<Cell>]| -> Vec<Option<String>> {
            r.iter()
                .map(|c| c.as_ref().map(|c| c.value.clone()))
                .collect()
        };
        let rows: Vec<Vec<Option<String>>> = match &self.body {
            Body::Csv => {
                let Some(mut rows) = CsvRows::open(&self.text) else {
                    return;
                };
                let mut row = Vec::new();
                let mut out = Vec::new();
                while out.len() < GROUP_SAMPLE_ROWS && rows.next_row(&mut row) {
                    out.push(values(&row));
                }
                out
            }
            Body::Parsed(t) => t
                .rows
                .iter()
                .take(GROUP_SAMPLE_ROWS)
                .map(|r| values(r))
                .collect(),
        };
        let view: Vec<Vec<Option<&str>>> = rows
            .iter()
            .map(|r| r.iter().map(Option::as_deref).collect())
            .collect();
        self.groups = table_shape::group_columns(&view, width);
        if !self.groups.is_empty() {
            debug!(table = %self.name, columns = ?self.groups, "group columns fill down");
        }
    }

    /// Where the cell at char `ch`, on 0-based `line` and in column `col`, sits: the
    /// sheet and cell for a spreadsheet, else the 1-based line, plus the file.
    fn doc_at(&self, idx: &TextIndex<'_>, ch: usize, line: usize, col: usize) -> DocLocator {
        let mut d = DocLocator::default();
        let line = line + self.line_base;
        if let Some(map) = self.locator {
            let i = map.spans.partition_point(|s| s.0 <= ch + self.char_base);
            if let Some((start, end, loc)) = i.checked_sub(1).and_then(|i| map.spans.get(i)) {
                d = loc.clone();
                if d.sheet.is_some() {
                    if let Some(cell) =
                        self.cell_of(idx, *start, *end, d.cell_range.as_deref(), line, ch, col)
                    {
                        d.cell_range = Some(cell);
                    }
                }
            }
        }
        // A line of the converted text means nothing beside the document's own place
        // (sheet, page, paragraph, slide, chapter): it is cited only when there is none.
        if d.sheet.is_none()
            && d.line.is_none()
            && d.page.is_none()
            && d.paragraph.is_none()
            && d.slide.is_none()
            && d.chapter.is_none()
        {
            d.line = Some(line as u32 + 1);
            // Rows read from records cite the record and the field, not the CSV line.
            if let Some(map) = self.locator.filter(|m| !m.records.is_empty()) {
                d.line = Some(map.record_of_line(line as u32 + 1));
                if let Some(h) = self.headers.get(col) {
                    d.pointer = Some(format!(
                        "/{}",
                        h.trim().replace('~', "~0").replace('/', "~1")
                    ));
                }
            }
        }
        if d.file.is_none() {
            d.file = self.file.clone();
        }
        d
    }

    /// The provenance of the text between chars `start` and `end` of the table's text,
    /// at the document's own char offsets.
    fn prov(&self, idx: &TextIndex<'_>, start: usize, end: usize, doc: DocLocator) -> Provenance {
        provenance(
            idx.slice(start, end),
            start + self.char_base,
            end + self.char_base,
            doc,
        )
    }

    /// The single cell (`C7`) of a sheet segment `A1:E50` that holds the value at char
    /// `ch` on `line`: one text line per sheet row, or, when a cell breaks its line
    /// (Excel Alt+Enter), one CSV record per sheet row.
    #[allow(clippy::too_many_arguments)]
    fn cell_of(
        &self,
        idx: &TextIndex<'_>,
        start: usize,
        end: usize,
        range: Option<&str>,
        line: usize,
        ch: usize,
        col: usize,
    ) -> Option<String> {
        let (a, b) = range?.split_once(':')?;
        let ((c1, r1), (_, r2)) = (parse_cell(a)?, parse_cell(b)?);
        let rows = r2.checked_sub(r1)? as usize;
        let first_line = idx.locate(start).1;
        let last_line = idx.locate(end.saturating_sub(1).max(start)).1;
        let at = if rows == last_line - first_line {
            line.checked_sub(first_line)?
        } else {
            let (at, records) = record_of(idx.slice(start, end), ch.checked_sub(start)?)?;
            (records == rows + 1).then_some(at)?
        };
        let row = r1 + at as u32;
        Some(format!("{}{row}", col_letters(c1 + col as u32)))
    }
}

// ---------------------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NameCol {
    /// The cell names the row; rows with the same name are one entity.
    Value(usize),
    /// A key column: the row is named `<Type> <key>`.
    Keyed(usize),
    /// No usable column: the row is named `<Type> <row number>`.
    Row,
}

struct Plan {
    row_type: String,
    name_col: NameCol,
    /// Property key and type per column; `None` for the name column.
    props: Vec<Option<(String, Datatype)>>,
    /// Per column: how formatted numbers (`$1,234.56`, `12.5%`, `(20)`) are read.
    nums: Vec<Option<NumberFormat>>,
    /// Per column: the unit of a number column (`USD`, `%`, `천원`).
    units: Vec<Option<String>>,
    /// Per column: the values a column of value labels takes, when every sampled cell
    /// is one of its labels (a code without a label leaves the column open).
    enums: Vec<Option<Vec<String>>>,
    /// Total and footnote rows, by row number, that are no records.
    left_out: BTreeMap<usize, LeftOut>,
    /// Column, entity type, relation type, and the separator of a list column (one
    /// entity per piece of a cell).
    dims: Vec<(usize, String, String, Option<Separator>)>,
    /// Column, target table, target column, relation type, cardinality.
    fks: Vec<(usize, usize, usize, String, &'static str)>,
    /// Columns other tables point at.
    targeted: Vec<usize>,
    keys: Vec<String>,
    rows_sampled: usize,
}

pub(crate) fn type_str(dt: Datatype) -> &'static str {
    match dt {
        Datatype::Boolean => "boolean",
        Datatype::Integer => "integer",
        Datatype::Decimal => "number",
        Datatype::Date => "date",
        Datatype::DateTime => "datetime",
        Datatype::String => "string",
    }
}

/// `Unit Price (USD)` -> `unit_price_usd`.
pub(crate) fn prop_key(header: &str, i: usize) -> String {
    let mut out = String::with_capacity(header.len());
    for c in header.trim().chars() {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        format!("column_{}", i + 1)
    } else {
        out
    }
}

fn is_generic(header: &str) -> bool {
    let c = compact(header);
    c.is_empty()
        || c.starts_with("column")
        || GENERIC_HEADERS.iter().any(|g| *g == c)
        || oa_names::ROW_NAME_COLUMNS
            .iter()
            .chain(NAME_HEADERS)
            .any(|n| compact(n) == c)
}

fn is_key_like(header: &str) -> bool {
    profile::key_name_score(header, "") >= 4
}

/// Words a column name uses for another row of its own table: the parent of a tree, the
/// manager in a chain of employees.
const SELF_REF_WORDS: &[&str] = &[
    "parent",
    "manager",
    "managedby",
    "supervisor",
    "superior",
    "reportsto",
    "reportingto",
    "boss",
    "mentor",
    "referredby",
    "referrer",
    "predecessor",
    "successor",
    "supersededby",
    "replacedby",
    "상위",
    "부모",
    "상사",
    "上位",
    "上司",
    "親",
];

/// Whether a column name reads as a link to another row of its table: it names a parent,
/// a manager or the like, and nothing else but a key suffix or a key-like name
/// (`parent_id`, `parent_category_id`, `reports_to`; not `manager_count`).
fn is_self_ref_name(header: &str) -> bool {
    let c = compact(header);
    SELF_REF_WORDS.iter().any(|w| {
        c.find(w).is_some_and(|at| {
            let rest = format!("{}{}", &c[..at], &c[at + w.len()..]);
            rest.is_empty() || is_key_like(&rest) || is_key_like(header)
        })
    })
}

/// Evidence that column `ci` holds keys of its own table's key column `pk` in the
/// profile sample: at least two distinct values are keys of other rows, and they are most
/// of its values. A row naming itself (a root marked by its own key) is no link.
fn self_reference(raw: &RawTable, prof: &TableProfile, ci: usize, pk: usize) -> Option<String> {
    let (c, k) = (&prof.columns[ci], &prof.columns[pk]);
    let comparable = |d: Datatype| matches!(d, Datatype::Integer | Datatype::String);
    if !comparable(c.datatype) || !comparable(k.datatype) || c.distinct < 2 {
        return None;
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut hit = 0usize;
    for (v, own) in raw.values[ci].iter().zip(&raw.values[pk]) {
        let Some(v) = v.as_deref().map(profile::norm_key) else {
            continue;
        };
        if own.as_deref().map(profile::norm_key).as_ref() == Some(&v) {
            continue;
        }
        if k.keys.contains(&v) && !seen.contains(&v) {
            hit += 1;
        }
        seen.insert(v);
    }
    (hit >= 2 && hit * 2 > seen.len()).then(|| {
        format!(
            "{hit}/{} distinct values are keys of other rows",
            seen.len()
        )
    })
}

/// Most characters and words of any sampled value of each column.
fn widths(raw: &RawTable) -> Vec<(usize, usize)> {
    raw.values
        .iter()
        .map(|col| {
            col.iter().flatten().fold((0, 0), |(c, w), v| {
                (
                    c.max(v.chars().count()),
                    w.max(v.split_whitespace().count()),
                )
            })
        })
        .collect()
}

/// The profile sample of a table: at most [`PROFILE_ROWS`] rows, column-major, without its
/// total and footnote rows, which are returned by row number. The rows past the sample are
/// read only to find those rows.
fn sample(src: &Source<'_>) -> (RawTable, BTreeMap<usize, LeftOut>) {
    let n = src.headers.len();
    let mut values: Vec<Vec<Option<String>>> = vec![Vec::new(); n];
    let mut rows = 0usize;
    let mut truncated = false;
    let mut scan = RowScan::default();
    src.each_row(|row, _| {
        scan.push(row);
        if rows >= PROFILE_ROWS {
            truncated = true;
            return true;
        }
        for (i, col) in values.iter_mut().enumerate() {
            col.push(
                row.get(i)
                    .and_then(Option::as_ref)
                    .map(|c| src.read(i, &c.value).trim().to_string())
                    .filter(|v| !v.is_empty()),
            );
        }
        rows += 1;
        true
    });
    let left_out = scan.finish();
    let sampled = rows;
    for &k in left_out.keys().rev().filter(|&&k| k < sampled) {
        for col in values.iter_mut() {
            col.remove(k);
        }
        rows -= 1;
    }
    let raw = RawTable {
        rel_path: src.name.clone(),
        source_kind: "csv",
        columns: src.headers.clone(),
        values,
        type_hints: vec![None; n],
        parse: Default::default(),
        rows,
        truncated,
    };
    (raw, left_out)
}

/// Reads columns of formatted numbers as numbers (the shared profile, which OntologyBench
/// scores, keeps them as text) and finds each number column's unit: the one its values
/// carry, else the one its header names (`Price (USD)`), else the one the table's title or
/// a footnote states.
fn number_columns(
    src: &Source<'_>,
    raw: &RawTable,
    prof: &mut TableProfile,
    left_out: &BTreeMap<usize, LeftOut>,
) -> (Vec<Option<NumberFormat>>, Vec<Option<String>>) {
    let stated = src.unit.clone().or_else(|| {
        left_out.values().find_map(|l| match l {
            LeftOut::Footnote(t) => table_rows::stated_unit(t),
            LeftOut::Total => None,
        })
    });
    let mut nums = Vec::with_capacity(raw.columns.len());
    let mut units = Vec::with_capacity(raw.columns.len());
    for (i, header) in raw.columns.iter().enumerate() {
        let col = &mut prof.columns[i];
        let values = raw.values[i].iter().flatten().map(String::as_str);
        let plain_number = matches!(col.datatype, Datatype::Integer | Datatype::Decimal);
        // Quantities with a physical unit (`1.5 t`, `Weight (g)`): one unit for the column.
        let title = (!col.is_year && !is_key_like(header))
            .then_some(stated.as_deref())
            .flatten();
        let measured = (!is_key_like(header) && (plain_number || col.datatype == Datatype::String))
            .then(|| table_rows::measure_format(header, values.clone(), title))
            .flatten();
        if let Some((f, unit)) = measured {
            col.datatype = if f.integer {
                Datatype::Integer
            } else {
                Datatype::Decimal
            };
            info!(table = %src.name, column = %header, unit, "column of quantities read in one unit");
            nums.push(Some(f));
            units.push(Some(unit.to_string()));
            continue;
        }
        let fmt = (col.datatype == Datatype::String)
            .then(|| table_rows::number_format(values))
            .flatten();
        if let Some(f) = fmt {
            col.datatype = if f.integer {
                Datatype::Integer
            } else {
                Datatype::Decimal
            };
            debug!(table = %src.name, column = %header, unit = ?f.unit, decimal_comma = f.decimal_comma, "formatted numbers read as numbers");
        }
        let number = matches!(col.datatype, Datatype::Integer | Datatype::Decimal);
        let unit = fmt
            .and_then(|f| f.unit)
            .or_else(|| number.then(|| table_rows::header_unit(header)).flatten())
            .map(str::to_string)
            .or_else(|| {
                (number && !col.is_year && !is_key_like(header))
                    .then(|| stated.clone())
                    .flatten()
            });
        nums.push(fmt);
        units.push(unit);
    }
    (nums, units)
}

fn pick_name(
    raw: &RawTable,
    prof: &TableProfile,
    wide: &[(usize, usize)],
    plain: &dyn Fn(usize) -> bool,
) -> NameCol {
    let rows = prof.rows;
    let col = |i: usize| &prof.columns[i];
    let unique_text = |i: usize| {
        let c = col(i);
        !plain(i)
            && c.datatype == Datatype::String
            && c.non_null > 0
            && c.distinct == c.non_null
            && c.non_null * 10 >= rows * 9
            && wide[i].0 <= MAX_NAME_CHARS
            && !table_rows::quantities(raw.values[i].iter().flatten().map(String::as_str))
    };
    for wanted in oa_names::ROW_NAME_COLUMNS.iter().chain(NAME_HEADERS) {
        let w = compact(wanted);
        if let Some(i) = raw
            .columns
            .iter()
            .position(|h| compact(h) == w)
            .filter(|&i| unique_text(i))
        {
            return NameCol::Value(i);
        }
    }
    if let Some(i) =
        (0..raw.columns.len()).find(|&i| unique_text(i) && !is_key_like(&raw.columns[i]))
    {
        return NameCol::Value(i);
    }
    if let [pk] = prof.primary_key[..] {
        return NameCol::Keyed(pk);
    }
    if let Some(i) = (0..raw.columns.len()).find(|&i| {
        let c = col(i);
        !plain(i)
            && c.datatype == Datatype::String
            && !is_key_like(&raw.columns[i])
            && c.non_null * 2 >= rows
            && c.non_null > 0
            && wide[i].0 <= MAX_NAME_CHARS
    }) {
        return NameCol::Value(i);
    }
    NameCol::Row
}

fn plan_tables(sources: &[Source<'_>]) -> Vec<Plan> {
    let (raws, mut left_outs): (Vec<RawTable>, Vec<_>) = sources.iter().map(sample).unzip();
    let mut profiles: Vec<TableProfile> = raws.iter().map(profile::profile_table).collect();
    let mut numbers: Vec<_> = sources
        .iter()
        .zip(&raws)
        .zip(profiles.iter_mut())
        .zip(&left_outs)
        .map(|(((src, raw), prof), left)| number_columns(src, raw, prof, left))
        .collect();
    // A key the reader computed (a shape's bbox) names no row.
    for (t, prof) in profiles.iter_mut().enumerate() {
        if prof.primary_key.iter().any(|&i| sources[t].plain(i)) {
            prof.primary_key.clear();
        }
    }
    let mut plans: Vec<Plan> = Vec::with_capacity(sources.len());
    let mut types: Vec<String> = Vec::new();
    for (t, (raw, prof)) in raws.iter().zip(&profiles).enumerate() {
        let wide = widths(raw);
        // A computed column or a coded one (`sex`) never names a row.
        let name_col = pick_name(raw, prof, &wide, &|i| {
            sources[t].plain(i) || sources[t].labelled(i)
        });
        let table_type = oa_names::table_entity_type(&sources[t].name);
        let row_type = match name_col {
            NameCol::Value(i) if !is_generic(&raw.columns[i]) => {
                oa_names::table_entity_type(&raw.columns[i])
            }
            _ => table_type,
        };
        if !types.contains(&row_type) {
            types.push(row_type.clone());
        }
        let name_idx = match name_col {
            NameCol::Value(i) => Some(i),
            _ => None,
        };
        let mut used: HashSet<String> = HashSet::from(["name".to_string()]);
        let props: Vec<Option<(String, Datatype)>> = raw
            .columns
            .iter()
            .enumerate()
            .map(|(i, h)| {
                if Some(i) == name_idx {
                    return None;
                }
                let base = prop_key(h, i);
                let mut key = base.clone();
                let mut n = 2;
                while !used.insert(key.clone()) {
                    key = format!("{base}_{n}");
                    n += 1;
                }
                Some((key, prof.columns[i].datatype))
            })
            .collect();
        let keys: Vec<String> = prof
            .primary_key
            .iter()
            .map(|&i| match &props[i] {
                Some((k, _)) => k.clone(),
                None => "name".to_string(),
            })
            .collect();
        let (nums, units) = std::mem::take(&mut numbers[t]);
        let enums = (0..raw.columns.len())
            .map(|i| {
                let c = sources[t].info.get(i).copied().flatten()?;
                if c.values.is_empty() {
                    return None;
                }
                let labels = c.enum_values();
                let closed = raw.values[i].iter().flatten().all(|v| labels.contains(v));
                if !closed {
                    debug!(table = %sources[t].name, column = %raw.columns[i], "coded column holds codes without a label; no enum_values");
                }
                closed.then_some(labels)
            })
            .collect();
        plans.push(Plan {
            row_type,
            name_col,
            props,
            nums,
            units,
            enums,
            left_out: std::mem::take(&mut left_outs[t]),
            dims: Vec::new(),
            fks: Vec::new(),
            targeted: Vec::new(),
            keys,
            rows_sampled: prof.rows,
        });
    }

    // Foreign keys between tables (sheets of a workbook, files of an archive or folder).
    if sources.len() > 1 {
        for j in profile::infer_joins(&raws, &profiles) {
            let Some((ci, ki)) = j.single() else { continue };
            if j.from == j.to
                || plans[j.from].fks.iter().any(|f| f.0 == ci)
                || sources[j.from].plain(ci)
                || sources[j.to].plain(ki)
            {
                continue;
            }
            if matches!(plans[j.from].name_col, NameCol::Value(c) if c == ci) {
                continue;
            }
            let rel = oa_names::fk_relation_name(&raws[j.from].columns[ci], &sources[j.to].name);
            debug!(
                from = %sources[j.from].name,
                to = %sources[j.to].name,
                relation = %rel,
                cardinality = j.cardinality,
                "foreign key between tables inferred"
            );
            plans[j.from].fks.push((ci, j.to, ki, rel, j.cardinality));
            if !plans[j.to].targeted.contains(&ki) {
                plans[j.to].targeted.push(ki);
            }
        }
    }

    // A column naming another row of the same table (`parent_id`, `manager_id`,
    // `reports_to`): a tree or a chain of rows, linked like a foreign key into the table.
    for (t, (raw, prof)) in raws.iter().zip(&profiles).enumerate() {
        let [pk] = prof.primary_key[..] else { continue };
        for ci in 0..raw.columns.len() {
            if ci == pk
                || plans[t].fks.iter().any(|f| f.0 == ci)
                || matches!(plans[t].name_col, NameCol::Value(c) if c == ci)
                || !is_self_ref_name(&raw.columns[ci])
            {
                continue;
            }
            let Some(evidence) = self_reference(raw, prof, ci, pk) else {
                continue;
            };
            let rel = oa_names::fk_relation_name(&raw.columns[ci], &sources[t].name);
            debug!(
                table = %sources[t].name,
                column = %raw.columns[ci],
                key = %raw.columns[pk],
                relation = %rel,
                evidence = %evidence,
                "self-referencing foreign key inferred"
            );
            plans[t].fks.push((ci, t, pk, rel, "many_to_one"));
            if !plans[t].targeted.contains(&pk) {
                plans[t].targeted.push(pk);
            }
        }
    }

    // Repeated short values become entities of their own.
    for (t, (raw, prof)) in raws.iter().zip(&profiles).enumerate() {
        let wide = widths(raw);
        let skip: Vec<usize> = match plans[t].name_col {
            NameCol::Value(i) | NameCol::Keyed(i) => vec![i],
            NameCol::Row => Vec::new(),
        };
        let mut dims = Vec::new();
        for (i, h) in raw.columns.iter().enumerate() {
            if dims.len() >= MAX_DIMENSIONS_PER_TABLE {
                break;
            }
            let c = &prof.columns[i];
            let excluded = skip.contains(&i)
                || sources[t].plain(i)
                || sources[t].labelled(i)
                || prof.primary_key.contains(&i)
                || plans[t].fks.iter().any(|f| f.0 == i)
                || c.datatype != Datatype::String
                || is_key_like(h)
                || is_generic(h);
            // A list column (`Alice Kim, Bob Lee`, `rust|cli`): one entity per piece.
            let list = (!excluded)
                .then(|| {
                    list_cells::column_separator(
                        h,
                        raw.values[i].iter().flatten().map(String::as_str),
                    )
                })
                .flatten();
            if let Some(sep) = list {
                let ty = oa_names::table_entity_type(h);
                if ty == plans[t].row_type {
                    continue;
                }
                if !types.contains(&ty) {
                    if types.len() >= MAX_ENTITY_TYPES {
                        debug!(table = %sources[t].name, column = i, "entity type cap reached; list column kept as a property");
                        continue;
                    }
                    types.push(ty.clone());
                }
                let rel = list_relation_name(h);
                debug!(table = %sources[t].name, column = %h, separator = sep.name(), entity_type = %ty, relation = %rel, "list column becomes one entity per value");
                dims.push((i, ty, rel, Some(sep)));
                continue;
            }
            let repeated = c.non_null >= 2
                && c.distinct >= 1
                && c.distinct < c.non_null
                && c.distinct <= MAX_DIMENSION_VALUES
                && (c.distinct <= 64 || c.distinct * 2 <= c.non_null);
            if skip.contains(&i)
                || sources[t].plain(i)
                || prof.primary_key.contains(&i)
                || plans[t].fks.iter().any(|f| f.0 == i)
                || c.datatype != Datatype::String
                || !repeated
                || wide[i].0 > MAX_DIMENSION_CHARS
                || wide[i].1 > MAX_DIMENSION_WORDS
                || is_key_like(h)
                || is_generic(h)
            {
                continue;
            }
            let ty = oa_names::table_entity_type(h);
            if ty == plans[t].row_type {
                continue;
            }
            if !types.contains(&ty) {
                if types.len() >= MAX_ENTITY_TYPES {
                    debug!(table = %sources[t].name, column = i, "entity type cap reached; column kept as a property");
                    continue;
                }
                types.push(ty.clone());
            }
            let rel = oa_names::fk_relation_name(h, h);
            dims.push((i, ty, rel, None));
        }
        plans[t].dims = dims;
    }
    plans
}

// ---------------------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------------------

pub(crate) fn typed(v: &str, dt: Datatype) -> Option<Value> {
    match dt {
        Datatype::Integer => v.parse::<i64>().ok().map(Value::from),
        Datatype::Decimal => v
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number),
        Datatype::Boolean => match v.to_ascii_lowercase().as_str() {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        },
        Datatype::Date | Datatype::DateTime | Datatype::String => {
            Some(Value::String(crate::ir::nfc(v).into_owned()))
        }
    }
}

/// The facts read so far. Ids are found by a hash of the id pointing at the fact, not by
/// a copy of every id: a table of a hundred thousand rows would hold each id twice.
#[derive(Default)]
struct Facts {
    entities: Vec<Entity>,
    index: HashMap<u64, usize>,
    relations: Vec<Relation>,
    seen: HashMap<u64, usize>,
    /// Entity and relation ids whose hash an earlier, different id already had
    /// (practically never).
    spill_entities: HashSet<String>,
    spill_relations: HashSet<String>,
}

fn id_hash(id: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    id.hash(&mut h);
    h.finish()
}

impl Facts {
    fn has_entity(&self, id: &str) -> bool {
        match self.index.get(&id_hash(id)) {
            Some(&i) if self.entities[i].id == id => true,
            Some(_) => self.spill_entities.contains(id),
            None => false,
        }
    }

    fn add_entity(&mut self, e: Entity) -> String {
        let id = e.id.clone();
        let h = id_hash(&id);
        match self.index.get(&h) {
            None => {
                self.index.insert(h, self.entities.len());
                self.entities.push(e);
            }
            Some(&i) if self.entities[i].id == id => {}
            Some(_) => {
                if self.spill_entities.insert(id.clone()) {
                    self.entities.push(e);
                }
            }
        }
        id
    }

    fn add_relation(&mut self, ty: &str, s: &str, t: &str, prov: Provenance) {
        let id = stable_relation_id(ty, s, t);
        let h = id_hash(&id);
        let new = match self.seen.get(&h) {
            None => {
                self.seen.insert(h, self.relations.len());
                true
            }
            Some(&i) if self.relations[i].id == id => false,
            Some(_) => self.spill_relations.insert(id.clone()),
        };
        if new {
            self.relations.push(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id,
                relation_type: ty.to_string(),
                source_id: s.to_string(),
                target_id: t.to_string(),
                properties: BTreeMap::new(),
                provenance: vec![prov],
                confidence: Some(1.0),
            });
        }
    }
}

fn provenance(evidence: &str, start: usize, end: usize, doc: DocLocator) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.char_start = Some(start);
    p.char_end = Some(end);
    p.evidence = Some(evidence.to_string());
    p.verified = Some(true);
    p.doc = doc;
    p
}

/// A link's provenance: the source text from the row's name cell to the link cell when
/// short, else the link cell alone; located at the link cell. A link cell that repeats
/// a cell of another row (`copied`: a merged or group cell) is quoted alone, where it
/// is written.
fn link_provenance(
    src: &Source<'_>,
    idx: &TextIndex<'_>,
    from: &Cell,
    to: &Cell,
    line: usize,
    col: usize,
    copied: bool,
) -> Provenance {
    if copied {
        let line = idx.locate(to.char_start).1;
        let doc = src.doc_at(idx, to.char_start, line, col);
        return src.prov(idx, to.char_start, to.char_end, doc);
    }
    let doc = src.doc_at(idx, to.char_start, line, col);
    let (s, e) = (
        from.char_start.min(to.char_start),
        from.char_end.max(to.char_end),
    );
    if e - s <= MAX_RELATION_QUOTE {
        src.prov(idx, s, e, doc)
    } else {
        src.prov(idx, to.char_start, to.char_end, doc)
    }
}

/// Records where a left-out row was (`line 8`, `cell A8`) and, for a footnote, its text
/// as written.
fn note_left_out(
    src: &Source<'_>,
    idx: &TextIndex<'_>,
    row: &[Option<Cell>],
    copied: &[bool],
    why: &LeftOut,
    out: &mut LeftOutRows,
) {
    let mut cells = row
        .iter()
        .enumerate()
        .filter(|(i, _)| !copied.get(*i).copied().unwrap_or(false))
        .filter_map(|(i, c)| Some((i, c.as_ref()?)));
    let Some((col, first)) = cells.next() else {
        return;
    };
    let end = cells
        .next_back()
        .map_or(first.char_end, |(_, c)| c.char_end);
    let line = idx.locate(first.char_start).1;
    let doc = src.doc_at(idx, first.char_start, line, col);
    let place = match (&doc.cell_range, doc.line) {
        (Some(cell), _) if doc.sheet.is_some() => format!("cell {cell}"),
        (_, Some(l)) => format!("line {l}"),
        _ => match (doc.paragraph, doc.slide, doc.chapter) {
            (Some(p), _, _) => format!("paragraph {p}"),
            (_, Some(s), _) => format!("slide {s}"),
            (_, _, Some(c)) => format!("chapter {c}"),
            _ => format!("line {}", line + src.line_base + 1),
        },
    };
    match why {
        LeftOut::Total => out.totals.push(place),
        LeftOut::Footnote(_) => out
            .footnotes
            .push((place, idx.slice(first.char_start, end).to_string())),
    }
}

/// `authors` -> `HAS_AUTHOR`, `Tech Stacks` -> `HAS_TECH_STACK`: the relation a list
/// column makes, named like a JSON array of the same key (`tree_induce`).
fn list_relation_name(header: &str) -> String {
    let parts: Vec<&str> = header
        .split(|c: char| !c.is_alphanumeric())
        .filter(|p| !p.is_empty())
        .collect();
    let Some((last, head)) = parts.split_last() else {
        return oa_names::fk_relation_name(header, header);
    };
    let mut words: Vec<String> = head.iter().map(|w| w.to_string()).collect();
    words.push(oa_names::singularize(last));
    let joined = words.join("_");
    oa_names::fk_relation_name(&joined, &joined)
}

/// One entity per value of a list cell, each linked from the row: the entity and its
/// link are both cited at that value's own place in the cell, never the whole cell. A
/// value met in an earlier row is the same entity.
#[allow(clippy::too_many_arguments)]
fn list_cell(
    src: &Source<'_>,
    idx: &TextIndex<'_>,
    facts: &mut Facts,
    c: &Cell,
    col: usize,
    ty: &str,
    rel: &str,
    sep: Separator,
    row_id: &str,
) {
    let raw = idx.slice(c.char_start, c.char_end);
    for (text, s, e) in list_cells::locate(&c.value, raw, sep) {
        let value = crate::ir::nfc(text);
        let value = value.as_ref();
        let (start, end) = (c.char_start + s, c.char_start + e);
        let line = idx.locate(start).1;
        let doc = src.doc_at(idx, start, line, col);
        let prov = src.prov(idx, start, end, doc);
        let id = stable_entity_id(ty, value);
        if !facts.has_entity(&id) {
            let mut props = BTreeMap::new();
            props.insert("name".to_string(), Value::String(value.to_string()));
            facts.add_entity(Entity {
                typed_by_source: false,
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: id.clone(),
                entity_type: ty.to_string(),
                properties: props,
                aliases: Vec::new(),
                provenance: vec![prov.clone()],
                confidence: Some(1.0),
            });
        }
        facts.add_relation(rel, row_id, &id, prov);
    }
}

/// At most this many values a foreign-key warning quotes.
const MAX_UNMATCHED_EXAMPLES: usize = 3;

/// The foreign-key values of one column that no row of the target table holds.
#[derive(Default)]
struct Unmatched {
    /// Rows whose value matched nothing: links left out.
    refs: usize,
    /// Distinct values, as keys are compared.
    distinct: HashSet<String>,
    /// Where the first [`MAX_UNMATCHED_EXAMPLES`] distinct values are (chars).
    examples: Vec<(usize, usize)>,
}

impl Unmatched {
    /// One more row whose value (`key` as compared, at `at` in its text) matched nothing.
    fn add(&mut self, key: String, at: (usize, usize)) {
        self.refs += 1;
        if self.distinct.insert(key) && self.examples.len() < MAX_UNMATCHED_EXAMPLES {
            self.examples.push(at);
        }
    }

    /// `orders.customer_id: 1 value without a matching row in customers (C9)`; a value
    /// on several rows counts once per row, as each is a link left out.
    fn warning(&self, table: &str, column: &str, target: &str, examples: &[&str]) -> String {
        let n = self.refs;
        let more = if self.distinct.len() > examples.len() {
            ", ..."
        } else {
            ""
        };
        format!(
            "{table}.{column}: {n} value{} without a matching row in {target} ({}{more})",
            if n == 1 { "" } else { "s" },
            examples.join(", ")
        )
    }
}

struct PendingFk {
    source: String,
    /// The table and column the value is in, for the warning when no row matches it.
    from: (usize, usize),
    /// Where the value is in its table's text (chars), to quote it in that warning: kept
    /// as offsets, not a copy, since nearly every value finds its row.
    at: (usize, usize),
    table: usize,
    col: usize,
    key: String,
    /// Which of the source table's foreign keys: its relation type is named there.
    fk: usize,
    prov: Provenance,
}

/// Plans and reads every table; the facts carry the induced schema.
fn induce(sources: &[Source<'_>]) -> Prebuilt {
    let started = Instant::now();
    info!(tables = sources.len(), "table schema induction started");
    let plans = plan_tables(sources);
    let mut facts = Facts::default();
    // Sized once from the row count: growing lists of a hundred thousand facts step by
    // step leaves every smaller copy behind in the allocator's cache.
    // A dimension adds at most `MAX_DIMENSION_VALUES` entities besides the rows.
    let (rows, links) = sources.iter().zip(&plans).fold((0, 0), |(r, l), (s, p)| {
        let n = s.row_hint();
        (
            r + n + p.dims.len() * MAX_DIMENSION_VALUES,
            l + n * (p.dims.len() + p.fks.len()),
        )
    });
    facts.entities.reserve(rows);
    facts.index.reserve(rows);
    facts.relations.reserve(links);
    facts.seen.reserve(links);
    let mut notes: Vec<String> = Vec::new();
    let mut key_maps: Vec<HashMap<(usize, String), String>> =
        (0..sources.len()).map(|_| HashMap::new()).collect();
    let mut pending: Vec<PendingFk> = Vec::new();
    // Foreign-key values met, and those no row of the target table holds.
    let mut refs = 0usize;
    let mut unresolved: BTreeMap<(usize, usize, usize), Unmatched> = BTreeMap::new();

    for (t, (src, plan)) in sources.iter().zip(&plans).enumerate() {
        let idx = TextIndex::new(&src.text);
        let mut row_no = 0usize;
        let mut at = 0usize;
        let mut left = LeftOutRows::default();
        let mut list_cells_split = 0usize;
        let repair = src.each_row(|row, copied| {
            let k = at;
            at += 1;
            if let Some(why) = plan.left_out.get(&k) {
                note_left_out(src, &idx, row, copied, why, &mut left);
                return true;
            }
            let is_copy = |i: usize| copied.get(i).copied().unwrap_or(false);
            // The row's own first cell: a copied cell stands where its value is written.
            let Some((first_col, first)) = row
                .iter()
                .enumerate()
                .filter(|(i, _)| !is_copy(*i))
                .filter_map(|(i, c)| c.as_ref().map(|c| (i, c)))
                .min_by_key(|(_, c)| c.char_start)
            else {
                return true;
            };
            row_no += 1;
            let line = idx.locate(first.char_start).1;
            let line_of = |i: usize, c: &Cell| {
                if is_copy(i) {
                    idx.locate(c.char_start).1
                } else {
                    line
                }
            };
            let cell = |i: usize| row.get(i).and_then(Option::as_ref);
            let (name, name_cell, name_col) = match plan.name_col {
                // Names in NFC: one written on macOS (decomposed Hangul) is the same row
                // entity as one written elsewhere; evidence keeps the source's spelling.
                NameCol::Value(i) if cell(i).is_some() => {
                    let c = cell(i).unwrap();
                    (
                        crate::ir::nfc(src.read(i, &c.value).trim()).into_owned(),
                        c,
                        i,
                    )
                }
                NameCol::Keyed(i) if cell(i).is_some() => {
                    let c = cell(i).unwrap();
                    (
                        format!(
                            "{} {}",
                            plan.row_type,
                            crate::ir::nfc(src.read(i, &c.value).trim())
                        ),
                        c,
                        i,
                    )
                }
                _ => (format!("{} {row_no}", plan.row_type), first, first_col),
            };
            let mut properties = BTreeMap::new();
            properties.insert("name".to_string(), Value::String(name.clone()));
            for (i, p) in plan.props.iter().enumerate() {
                let (Some((key, dt)), Some(c)) = (p, cell(i)) else {
                    continue;
                };
                // A coded cell is its label; its evidence keeps the code as written.
                let value = src.read(i, &c.value);
                let v = match &plan.nums[i] {
                    Some(f) => f.value(value),
                    None => typed(value.trim(), *dt),
                };
                if let Some(v) = v {
                    properties.insert(key.clone(), v);
                }
            }
            let doc = src.doc_at(
                &idx,
                name_cell.char_start,
                line_of(name_col, name_cell),
                name_col,
            );
            let versioned =
                properties.contains_key("recorded_at") || properties.contains_key("superseded_at");
            let identity = if versioned {
                serde_json::to_string(&properties).expect("JSON properties")
            } else {
                name.clone()
            };
            let (start, end) = if versioned {
                (
                    first.char_start,
                    row.iter()
                        .flatten()
                        .map(|c| c.char_end)
                        .max()
                        .unwrap_or(first.char_end),
                )
            } else {
                (name_cell.char_start, name_cell.char_end)
            };
            let row_id = facts.add_entity(Entity {
                typed_by_source: false,
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: stable_entity_id(&plan.row_type, &identity),
                entity_type: plan.row_type.clone(),
                properties,
                aliases: Vec::new(),
                provenance: vec![src.prov(&idx, start, end, doc)],
                confidence: Some(1.0),
            });
            for &k in &plan.targeted {
                if let Some(c) = cell(k) {
                    key_maps[t]
                        .entry((k, profile::norm_key(src.read(k, &c.value))))
                        .or_insert_with(|| row_id.clone());
                }
            }
            for (i, ty, rel, sep) in &plan.dims {
                let Some(c) = cell(*i) else { continue };
                if let Some(sep) = sep {
                    list_cell(src, &idx, &mut facts, c, *i, ty, rel, *sep, &row_id);
                    list_cells_split += 1;
                    continue;
                }
                let value = crate::ir::nfc(src.read(*i, &c.value).trim());
                let value = value.as_ref();
                if value.is_empty() {
                    continue;
                }
                // A dimension value repeats on many rows: its entity is built once, at
                // its first row, and later rows only link to it.
                let dim_id = stable_entity_id(ty, value);
                if !facts.has_entity(&dim_id) {
                    let doc = src.doc_at(&idx, c.char_start, line_of(*i, c), *i);
                    let mut props = BTreeMap::new();
                    props.insert("name".to_string(), Value::String(value.to_string()));
                    facts.add_entity(Entity {
                        typed_by_source: false,
                        lineage: Default::default(),
                        status: None,
                        retracted_reason: None,
                        id: dim_id.clone(),
                        entity_type: ty.clone(),
                        properties: props,
                        aliases: Vec::new(),
                        provenance: vec![src.prov(&idx, c.char_start, c.char_end, doc)],
                        confidence: Some(1.0),
                    });
                }
                let prov = link_provenance(src, &idx, name_cell, c, line, *i, is_copy(*i));
                facts.add_relation(rel, &row_id, &dim_id, prov);
            }
            for (n, (i, to, k, rel, _)) in plan.fks.iter().enumerate() {
                let Some(c) = cell(*i) else { continue };
                refs += 1;
                // A table read before this one has all its keys: the link is made now,
                // not held with its provenance until every table is read.
                if *to < t {
                    let key = (*k, profile::norm_key(src.read(*i, &c.value)));
                    match key_maps[*to].get(&key) {
                        Some(target) => {
                            let prov =
                                link_provenance(src, &idx, name_cell, c, line, *i, is_copy(*i));
                            facts.add_relation(rel, &row_id, target, prov);
                        }
                        None => unresolved
                            .entry((t, *i, *to))
                            .or_default()
                            .add(key.1, (c.char_start, c.char_end)),
                    }
                    continue;
                }
                pending.push(PendingFk {
                    source: row_id.clone(),
                    from: (t, *i),
                    at: (c.char_start, c.char_end),
                    table: *to,
                    col: *k,
                    key: profile::norm_key(src.read(*i, &c.value)),
                    fk: n,
                    prov: link_provenance(src, &idx, name_cell, c, line, *i, is_copy(*i)),
                });
            }
            true
        });
        if let Some(w) = repair {
            let w = w.strip_prefix("table: ").unwrap_or(&w);
            notes.push(format!("table {}: {w}", src.name));
        }
        if let Some(w) = left.warning(&src.name) {
            info!(table = %src.name, totals = left.totals.len(), footnotes = left.footnotes.len(), "total and footnote rows left out");
            notes.push(w);
        }
        if row_no == 0 {
            notes.push(format!(
                "table {} has a header row but no data rows; only its schema was induced",
                src.name
            ));
        }
        if list_cells_split > 0 {
            debug!(table = %src.name, cells = list_cells_split, "list cells read one entity per value");
        }
        debug!(table = %src.name, rows = row_no, sampled = plan.rows_sampled, "table read without a model");
    }

    // A value no row of the target table holds links nothing: no row is made up for it
    // (no fact without its source), and the warning says what was left unlinked.
    for fk in pending {
        let key = (fk.col, fk.key);
        match key_maps[fk.table].get(&key) {
            // A row naming itself as its parent is a root, not a link.
            Some(target) if *target == fk.source => {}
            Some(target) => {
                let rel = &plans[fk.from.0].fks[fk.fk].3;
                facts.add_relation(rel, &fk.source, target, fk.prov)
            }
            None => unresolved
                .entry((fk.from.0, fk.from.1, fk.table))
                .or_default()
                .add(key.1, fk.at),
        }
    }
    let unmatched: usize = unresolved.values().map(|u| u.refs).sum();
    for ((t, col, to), u) in &unresolved {
        let column = sources[*t].headers.get(*col).map_or("", |h| h.trim());
        warn!(table = %sources[*t].name, column, target = %sources[*to].name, refs = u.refs, values = u.distinct.len(), "foreign key values without a matching row left unlinked");
        let idx = TextIndex::new(&sources[*t].text);
        let examples: Vec<&str> = u
            .examples
            .iter()
            .map(|&(s, e)| idx.slice(s, e).trim().trim_matches('"').trim())
            .collect();
        notes.push(u.warning(&sources[*t].name, column, &sources[*to].name, &examples));
    }
    if refs > 0 {
        info!(
            foreign_keys = plans.iter().map(|p| p.fks.len()).sum::<usize>(),
            links = refs - unmatched,
            unmatched,
            "foreign keys between tables resolved"
        );
    }

    let schema = build_schema(sources, &plans);
    info!(
        tables = sources.len(),
        entity_types = schema.entity_types.len(),
        relation_types = schema.relation_types.len(),
        entities = facts.entities.len(),
        relations = facts.relations.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "table schema induced without a model"
    );
    Prebuilt {
        nested: false,
        passages: Vec::new(),
        source_kind: None,
        original: None,
        held: Vec::new(),
        entities: facts.entities,
        relations: facts.relations,
        schema: Some(schema),
        notes,
    }
}

pub(crate) fn prop_def(ty: &str, required: bool) -> PropertyDef {
    PropertyDef {
        prop_type: ty.to_string(),
        required,
        description: None,
        enum_values: None,
        unit: None,
        aliases: Vec::new(),
    }
}

pub(crate) fn entity_def(name: &str, description: String) -> EntityTypeDef {
    EntityTypeDef {
        name: name.to_string(),
        description: Some(description),
        properties: BTreeMap::from([("name".to_string(), prop_def("string", true))]),
        keys: Vec::new(),
        synonyms: Vec::new(),
        iri: None,
        iri_source: None,
        same_as: Vec::new(),
        subclass_of: None,
        disjoint_with: Vec::new(),
        partition_key: Vec::new(),
        implied_name: false,
        related_synonyms: Vec::new(),
        broad_synonyms: Vec::new(),
        narrow_synonyms: Vec::new(),
        label: None,
    }
}

pub(crate) fn relation_def(
    name: &str,
    source: &str,
    target: &str,
    cardinality: &str,
    description: String,
) -> RelationTypeDef {
    RelationTypeDef {
        aliases: Vec::new(),
        roles: Default::default(),
        name: name.to_string(),
        description: Some(description),
        source: source.to_string(),
        target: target.to_string(),
        properties: BTreeMap::new(),
        cardinality: Some(cardinality.to_string()),
        iri: None,
        iri_source: None,
        same_as: Vec::new(),
        subclass_of: None,
        disjoint_with: Vec::new(),
        key_columns: Vec::new(),
        key_name: None,
        label: None,
        separator: None,
    }
}

fn build_schema(sources: &[Source<'_>], plans: &[Plan]) -> OntologySchema {
    let mut schema = OntologySchema::default();
    let mut pos: HashMap<String, usize> = HashMap::new();
    let mut entity = |schema: &mut OntologySchema, name: &str, desc: String| -> usize {
        *pos.entry(name.to_string()).or_insert_with(|| {
            schema.entity_types.push(entity_def(name, desc));
            schema.entity_types.len() - 1
        })
    };
    for (src, plan) in sources.iter().zip(plans) {
        let e = entity(
            &mut schema,
            &plan.row_type,
            format!("A row of table {}, induced without a model", src.name),
        );
        let def = &mut schema.entity_types[e];
        for (i, (prop, unit)) in plan.props.iter().zip(&plan.units).enumerate() {
            let info = src.info.get(i).copied().flatten();
            let Some((key, dt)) = prop else {
                // The name column's variable label describes `name`.
                if let (Some(label), Some(name)) = (
                    info.and_then(|c| c.label.clone()),
                    def.properties.get_mut("name"),
                ) {
                    name.description.get_or_insert(label);
                }
                continue;
            };
            def.properties.entry(key.clone()).or_insert_with(|| {
                let mut p = prop_def(type_str(*dt), false);
                p.unit = unit.clone();
                // What the file says of the column: its variable label, and its value
                // labels as the values the property takes.
                if let Some(c) = info {
                    p.description = c.label.clone();
                    p.enum_values = plan.enums[i].clone();
                }
                p
            });
        }
        if def.keys.is_empty() {
            def.keys = plan.keys.clone();
        }
        for (i, ty, _, _) in &plan.dims {
            let header = &src.headers[*i];
            let d = entity(
                &mut schema,
                ty,
                format!("A value of column {header} of table {}", src.name),
            );
            if schema.entity_types[d].keys.is_empty() {
                schema.entity_types[d].keys = vec!["name".to_string()];
            }
        }
    }
    let mut rel_seen: HashSet<(String, String, String)> = HashSet::new();
    for (src, plan) in sources.iter().zip(plans) {
        for (i, ty, rel, sep) in &plan.dims {
            if rel_seen.insert((rel.clone(), plan.row_type.clone(), ty.clone())) {
                let (card, desc) = match sep {
                    Some(s) => (
                        "many_to_many",
                        format!(
                            "Values of list column {} of table {}, split at each {}",
                            src.headers[*i],
                            src.name,
                            s.name()
                        ),
                    ),
                    None => (
                        "many_to_one",
                        format!("Column {} of table {}", src.headers[*i], src.name),
                    ),
                };
                schema
                    .relation_types
                    .push(relation_def(rel, &plan.row_type, ty, card, desc));
            }
        }
        for (i, to, _, rel, card) in &plan.fks {
            let target = &plans[*to].row_type;
            if rel_seen.insert((rel.clone(), plan.row_type.clone(), target.clone())) {
                schema.relation_types.push(relation_def(
                    rel,
                    &plan.row_type,
                    target,
                    card,
                    format!(
                        "Foreign key {} of table {} into table {}",
                        src.headers[*i], src.name, sources[*to].name
                    ),
                ));
            }
        }
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csv_source(text: &str, name: &str) -> Source<'static> {
        let text: &'static str = Box::leak(text.to_string().into_boxed_str());
        let (headers, body, unit) = read_tables(text, "text/csv").unwrap().remove(0);
        Source {
            text: Cow::Borrowed(text),
            name: name.to_string(),
            file: None,
            locator: None,
            headers,
            body,
            unit,
            char_base: 0,
            line_base: 0,
            copies: &[],
            groups: Vec::new(),
            info: Vec::new(),
        }
    }

    #[test]
    fn team_table_gets_dimensions_and_one_entity_per_value() {
        let src = csv_source(include_str!("../../examples/team.csv"), "team");
        let p = induce(&[src]);
        let s = p.schema.unwrap();
        assert_eq!(s.entity_types[0].name, "Person");
        assert!(s.entity_types.iter().any(|t| t.name == "Organization"));
        let orgs = p
            .entities
            .iter()
            .filter(|e| e.entity_type == "Organization")
            .count();
        assert_eq!(orgs, 3);
        assert!(p
            .relations
            .iter()
            .any(|r| r.relation_type == "HAS_ORGANIZATION"));
        for e in &p.entities {
            let pr = &e.provenance[0];
            assert_eq!(pr.verified, Some(true));
            assert!(pr.doc.line.is_some());
        }
    }

    #[test]
    fn table_induce_types_off_calendar_dates_as_strings() {
        let src = csv_source(
            "name,joined,born\nAda,2023-13-01,2001-02-03\nBob,2024-03-05,1999-12-31\n",
            "people",
        );
        let s = induce(&[src]).schema.unwrap();
        let props = &s.entity_types[0].properties;
        assert_eq!(props["joined"].prop_type, "string");
        assert_eq!(props["born"].prop_type, "date");
    }

    #[test]
    fn text_index_maps_chars_bytes_and_lines() {
        let text = "a,é\n가,b\n".repeat(400);
        let idx = TextIndex::new(&text);
        let chars: Vec<char> = text.chars().collect();
        for ch in [0usize, 3, 4, 5, 1000, 2001, chars.len() - 1] {
            let want: String = chars[ch..ch + 1].iter().collect();
            assert_eq!(idx.slice(ch, ch + 1), want);
            let lines = chars[..ch].iter().filter(|c| **c == '\n').count();
            assert_eq!(idx.locate(ch).1, lines);
        }
    }

    #[test]
    fn table_induce_self_ref_names_need_a_parent_word_and_nothing_else() {
        for h in [
            "parent_id",
            "Parent ID",
            "parent_category_id",
            "manager_id",
            "reports_to",
            "ReportsTo",
            "supervisor_id",
            "parent",
            "상위",
        ] {
            assert!(is_self_ref_name(h), "{h}");
        }
        for h in [
            "quantity",
            "rank",
            "level",
            "customer_id",
            "category_id",
            "manager_count",
            "parent_name",
        ] {
            assert!(!is_self_ref_name(h), "{h}");
        }
    }

    #[test]
    fn records_skip_line_breaks_inside_quoted_cells() {
        let t = "a,\"x\ny\",b\nc,d,e";
        assert_eq!(record_of(t, 0), Some((0, 2)));
        assert_eq!(record_of(t, 5), Some((0, 2)));
        assert_eq!(record_of(t, t.chars().count() - 1), Some((1, 2)));
    }

    #[test]
    fn cell_names_round_trip() {
        assert_eq!(col_letters(1), "A");
        assert_eq!(col_letters(27), "AA");
        assert_eq!(col_number("AA"), Some(27));
        assert_eq!(parse_cell("C12"), Some((3, 12)));
    }
}
