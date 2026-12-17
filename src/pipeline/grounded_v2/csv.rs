//! One streaming reader for CSV and TSV text, shared by the full-table parser and the
//! row-by-row path, so both see the same rows.
//!
//! Text declared as CSV/TSV is read leniently: a `sep=` line and title rows above the
//! header are skipped, blank and repeated headers get a name of their own, a short row is
//! padded and a long row keeps the cells under a header. Every repair is counted in
//! [`TableNotes`], which never holds a cell's value. Text that only looks like CSV keeps
//! the strict rule (at least 90% of the rows as wide as the header), so prose does not
//! turn into a table.

use std::collections::HashSet;

use super::structured::{Cell, Table};
use super::table_shape::{header_band, MAX_HEADER_ROWS};

/// Rows looked at to find the delimiter and the header.
const SAMPLE_ROWS: usize = 40;
/// Rows in which a title may stand above the header.
const TITLE_ROWS: usize = 20;
/// A title is only told from a header when the table below is at least this wide.
const MIN_TITLED_WIDTH: usize = 3;
const DELIMITERS: &[u8] = b",;\t|";
/// Stands for "no delimiter": each line of a one-column list is one cell.
const NO_DELIMITER: u8 = 0;

/// True when the input is declared as CSV or TSV.
pub fn is_declared(mime: &str) -> bool {
    let m = mime.to_ascii_lowercase();
    m.contains("csv") || m.contains("tab-separated")
}

/// What was repaired or left out while reading a table, as counts only.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TableNotes {
    pub sep_lines: usize,
    pub title_rows: usize,
    pub duplicate_headers: usize,
    pub blank_headers: usize,
    pub short_rows: usize,
    pub long_rows: usize,
    /// Filled cells past the last header, in `long_rows`.
    pub extra_cells: usize,
    /// Rows of undeclared text left out because their width differs from the header's.
    pub dropped_rows: usize,
    /// Sub-header rows merged into the header above them (`2023` over `매출`, `이익`).
    pub header_rows: usize,
    /// Blank cells of a group column that took the group's value from the row above.
    pub filled_cells: usize,
}

impl TableNotes {
    /// One line for `meta.warnings`, or `None` when the table was read as written.
    pub fn warning(&self) -> Option<String> {
        let parts: Vec<String> = [
            (self.sep_lines, "sep= line skipped", "sep= lines skipped"),
            (self.title_rows, "title row skipped", "title rows skipped"),
            (
                self.duplicate_headers,
                "duplicate header renamed",
                "duplicate headers renamed",
            ),
            (
                self.blank_headers,
                "blank header named by position",
                "blank headers named by position",
            ),
            (
                self.short_rows,
                "row shorter than the header",
                "rows shorter than the header",
            ),
            (
                self.long_rows,
                "row longer than the header",
                "rows longer than the header",
            ),
            (
                self.extra_cells,
                "cell past the last header dropped",
                "cells past the last header dropped",
            ),
            (
                self.dropped_rows,
                "row left out (not as wide as the header)",
                "rows left out (not as wide as the header)",
            ),
            (
                self.header_rows,
                "sub-header row merged into the header",
                "sub-header rows merged into the header",
            ),
            (
                self.filled_cells,
                "blank group cell filled from the row above",
                "blank group cells filled from the row above",
            ),
        ]
        .iter()
        .filter(|(n, _, _)| *n > 0)
        .map(|(n, one, many)| format!("{n} {}", if *n == 1 { one } else { many }))
        .collect();
        (!parts.is_empty()).then(|| format!("table: {}", parts.join(", ")))
    }
}

/// RFC 4180 records with quote handling and char offsets, one at a time. Blank lines are
/// skipped. A quote that never closes is read as an ordinary character, so it cannot
/// swallow the rest of the file.
#[derive(Debug, Clone)]
struct Reader<'a> {
    text: &'a str,
    pos: usize,
    chars: usize,
    delim: u8,
}

impl<'a> Reader<'a> {
    fn advance(&mut self, to: usize) {
        self.chars += self.text[self.pos..to].chars().count();
        self.pos = to;
    }

    fn cell(raw: &str, char_start: usize) -> Option<Cell> {
        let value = raw.trim();
        if value.is_empty() {
            return None;
        }
        let lead = raw.len() - raw.trim_start().len();
        let char_start = char_start + raw[..lead].chars().count();
        Some(Cell {
            char_start,
            char_end: char_start + value.chars().count(),
            value: value.to_string(),
        })
    }

    /// End of the field that runs on from `from`: the next delimiter, line end or text end.
    fn field_end(&self, from: usize) -> usize {
        self.text.as_bytes()[from..]
            .iter()
            .position(|&b| b == self.delim || b == b'\n' || b == b'\r')
            .map_or(self.text.len(), |n| from + n)
    }

    /// Byte position of the quote closing the one at `self.pos`.
    fn closing_quote(&self) -> Option<usize> {
        let b = self.text.as_bytes();
        let mut i = self.pos + 1;
        while i < b.len() {
            if b[i] == b'"' {
                if b.get(i + 1) == Some(&b'"') {
                    i += 1;
                } else {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    /// Reads the next record into `out`; false at the end of the text.
    fn next(&mut self, out: &mut Vec<Option<Cell>>) -> bool {
        let bytes = self.text.as_bytes();
        while self.pos < bytes.len() {
            out.clear();
            let mut quoted = false;
            loop {
                let closing = (bytes.get(self.pos) == Some(&b'"'))
                    .then(|| self.closing_quote())
                    .flatten();
                if let Some(close) = closing {
                    quoted = true;
                    let inner = &self.text[self.pos + 1..close];
                    // The span covers the cell as written (`""` included); the value
                    // has each doubled quote once.
                    let mut cell = Self::cell(inner, self.chars + 1);
                    if let Some(c) = cell.as_mut().filter(|_| inner.contains("\"\"")) {
                        c.value = c.value.replace("\"\"", "\"");
                    }
                    out.push(cell);
                    let end = self.field_end(close + 1);
                    self.advance(end);
                } else {
                    let end = self.field_end(self.pos);
                    out.push(Self::cell(&self.text[self.pos..end], self.chars));
                    self.advance(end);
                }
                match bytes.get(self.pos) {
                    Some(&b) if b == self.delim => self.advance(self.pos + 1),
                    Some(b'\r') if bytes.get(self.pos + 1) == Some(&b'\n') => {
                        self.advance(self.pos + 2);
                        break;
                    }
                    Some(_) => {
                        self.advance(self.pos + 1);
                        break;
                    }
                    None => break,
                }
            }
            if quoted || out.len() > 1 || out[0].is_some() {
                return true;
            }
        }
        false
    }
}

fn filled(row: &[Option<Cell>]) -> usize {
    row.iter().flatten().count()
}

/// The delimiter named by a leading `sep=;` line (Excel writes one), and where the text
/// after that line starts (bytes, chars).
fn sep_line(text: &str) -> Option<(u8, usize, usize)> {
    let start = text.len() - text.trim_start().len();
    let end = text[start..]
        .find(['\n', '\r'])
        .map_or(text.len(), |n| start + n);
    let line = text[start..end].trim_start_matches('"');
    let rest = line
        .get(..4)
        .filter(|p| p.eq_ignore_ascii_case("sep="))
        .map(|_| &line[4..])?;
    let delim = *rest.as_bytes().first()?;
    let only_padding = rest
        .bytes()
        .all(|b| b == delim || matches!(b, b'"' | b' ' | b','));
    (delim.is_ascii()
        && !delim.is_ascii_alphanumeric()
        && !matches!(delim, b'"' | b' ')
        && only_padding)
        .then(|| (delim, end, text[..end].chars().count()))
}

/// The delimiter under which most of the first rows have the same number of cells (at
/// least two); the wider table wins a tie.
fn steady_delimiter(from: &Reader<'_>) -> u8 {
    let mut best = (b',', (0usize, 0usize));
    let mut row = Vec::new();
    for &delim in DELIMITERS {
        let mut r = Reader {
            delim,
            ..from.clone()
        };
        let mut widths: Vec<usize> = Vec::with_capacity(SAMPLE_ROWS);
        while widths.len() < SAMPLE_ROWS && r.next(&mut row) {
            widths.push(row.len());
        }
        let score = widths
            .iter()
            .filter(|w| **w >= 2)
            .map(|w| (widths.iter().filter(|x| *x == w).count(), *w))
            .max()
            .unwrap_or_default();
        if score > best.1 {
            best = (delim, score);
        }
    }
    best.0
}

/// The delimiter with the most occurrences in the first line, for undeclared text.
fn first_line_delimiter(line: &str) -> u8 {
    let mut best = (b',', 0usize);
    for &d in DELIMITERS {
        let mut in_quotes = false;
        let n = line
            .bytes()
            .filter(|&b| {
                in_quotes ^= b == b'"';
                b == d && !in_quotes
            })
            .count();
        if n > best.1 {
            best = (d, n);
        }
    }
    best.0
}

/// Gives blank headers a name by position and repeated ones a number. Headers are compared
/// the way the schema reads them, without case, spacing or punctuation.
fn name_headers(cells: &[Option<Cell>], notes: &mut TableNotes) -> Vec<String> {
    let key = |h: &str| {
        let k: String = h
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if k.is_empty() {
            h.to_string()
        } else {
            k
        }
    };
    // Every written header is reserved first, so a made-up name never takes one.
    let mut taken: HashSet<String> = cells.iter().flatten().map(|c| key(&c.value)).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut free = |base: String, first: usize| {
        let mut name = if first == 1 {
            base.clone()
        } else {
            format!("{base}_{first}")
        };
        let mut n = first.max(2);
        while !taken.insert(key(&name)) {
            name = format!("{base}_{n}");
            n += 1;
        }
        name
    };
    cells
        .iter()
        .enumerate()
        .map(|(i, c)| match c {
            None => {
                notes.blank_headers += 1;
                free(format!("column_{}", i + 1), 1)
            }
            Some(c) if seen.insert(key(&c.value)) => c.value.clone(),
            Some(c) => {
                notes.duplicate_headers += 1;
                free(c.value.clone(), 2)
            }
        })
        .collect()
}

/// A declared CSV/TSV with its header found, read one row at a time.
pub struct CsvRows<'a> {
    pub headers: Vec<String>,
    pub notes: TableNotes,
    /// The title rows skipped above the header, as written (`(단위: 천원)` names a unit).
    pub titles: Vec<String>,
    reader: Reader<'a>,
    rows: usize,
}

impl<'a> CsvRows<'a> {
    /// Finds the delimiter and the header of a declared CSV/TSV.
    pub fn open(text: &'a str) -> Option<Self> {
        let mut notes = TableNotes::default();
        let mut reader = Reader {
            text,
            pos: 0,
            chars: 0,
            delim: b',',
        };
        match sep_line(text) {
            Some((delim, pos, chars)) => {
                notes.sep_lines = 1;
                reader = Reader {
                    text,
                    pos,
                    chars,
                    delim,
                };
            }
            None => reader.delim = steady_delimiter(&reader),
        }

        // The first rows, each with the reader as it stands after that row.
        let mut sample: Vec<(Vec<Option<Cell>>, Reader<'a>)> = Vec::new();
        let mut probe = reader.clone();
        let mut row = Vec::new();
        while sample.len() < SAMPLE_ROWS && probe.next(&mut row) {
            sample.push((std::mem::take(&mut row), probe.clone()));
        }
        let mut at = 0usize;
        let mut titles = Vec::new();
        if let Some(h) = sample
            .iter()
            .take(TITLE_ROWS + 1)
            .position(|(r, _)| filled(r) >= 2)
        {
            let below = &sample[h + 1..];
            let tabular = below.iter().filter(|(r, _)| filled(r) >= 2).count();
            let width = sample[h].0.iter().rposition(Option::is_some).unwrap_or(0) + 1;
            if width >= MIN_TITLED_WIDTH && tabular > 0 && tabular * 2 >= below.len() {
                titles = sample[..h]
                    .iter()
                    .filter(|(r, _)| filled(r) == 1)
                    .filter_map(|(r, _)| r.iter().flatten().next())
                    .map(|c| c.value.clone())
                    .collect();
                notes.title_rows = titles.len();
                at = h;
            }
        }
        sample.get(at)?;
        // A header written over two or three rows becomes one header.
        let top: Vec<Vec<Option<&str>>> = sample[at..]
            .iter()
            .take(MAX_HEADER_ROWS + 1)
            .map(|(r, _)| {
                r.iter()
                    .map(|c| c.as_ref().map(|c| c.value.as_str()))
                    .collect()
            })
            .collect();
        let (names, used) = header_band(&top);
        drop(top);
        notes.header_rows = used - 1;
        let header: Vec<Option<Cell>> = names
            .into_iter()
            .map(|n| {
                n.map(|value| Cell {
                    value,
                    char_start: 0,
                    char_end: 0,
                })
            })
            .collect();
        let at = at + used - 1;
        // Blank headers at the right end with nothing under them are only trailing commas.
        let body = &sample[at + 1..];
        let mut width = header.len();
        while width > 1
            && header[width - 1].is_none()
            && body
                .iter()
                .all(|(r, _)| r.get(width - 1).is_none_or(Option::is_none))
        {
            width -= 1;
        }
        let headers = name_headers(&header[..width], &mut notes);
        let mut reader = sample[at].1.clone();
        if width == 1 && notes.sep_lines == 0 {
            // A list of names: a comma in one of them does not start a second column. When
            // most lines do split, the first line was no header.
            let wide = body.iter().filter(|(r, _)| filled(r) >= 2).count();
            if wide * 2 > body.len() {
                return None;
            }
            reader.delim = NO_DELIMITER;
        }
        Some(Self {
            headers,
            notes,
            titles,
            reader,
            rows: 0,
        })
    }

    /// Reads the next row with data into `row`, as wide as the header; false at the end.
    pub fn next_row(&mut self, row: &mut Vec<Option<Cell>>) -> bool {
        let width = self.headers.len();
        while self.reader.next(row) {
            if filled(row) == 0 {
                continue;
            }
            if row.len() < width {
                self.notes.short_rows += 1;
            } else {
                let extra = filled(&row[width..]);
                self.notes.long_rows += usize::from(extra > 0);
                self.notes.extra_cells += extra;
            }
            row.resize(width, None);
            self.rows += 1;
            return true;
        }
        false
    }

    /// After the last row: false when most rows run past the header, so its names cannot
    /// be trusted to stand over the right cells.
    pub fn fits(&self) -> bool {
        self.notes.long_rows * 2 <= self.rows
    }
}

/// The whole table of a declared CSV/TSV.
pub fn parse_declared(text: &str) -> Option<Table> {
    let mut csv = CsvRows::open(text)?;
    let mut rows = Vec::new();
    let mut row = Vec::with_capacity(csv.headers.len());
    while csv.next_row(&mut row) {
        rows.push(std::mem::take(&mut row));
    }
    (!rows.is_empty() && csv.fits()).then_some(Table {
        headers: csv.headers,
        rows,
        header_rows: csv.notes.header_rows,
    })
}

/// The table of text that is not declared as CSV, when at least 90% of its rows are as
/// wide as its first one.
pub fn parse_undeclared(text: &str) -> Option<(Table, TableNotes)> {
    let first_line = text.lines().find(|l| !l.trim().is_empty())?;
    let mut reader = Reader {
        text,
        pos: 0,
        chars: 0,
        delim: first_line_delimiter(first_line),
    };
    let mut header = Vec::new();
    if !reader.next(&mut header) || header.len() < 2 {
        return None;
    }
    let width = header.len();
    let mut notes = TableNotes::default();
    let mut rows = Vec::new();
    let mut row = Vec::with_capacity(width);
    while reader.next(&mut row) {
        if row.len() == width {
            rows.push(std::mem::take(&mut row));
        } else {
            notes.dropped_rows += 1;
        }
    }
    let records = 1 + rows.len() + notes.dropped_rows;
    if records < 2 || (1 + rows.len()) * 10 < records * 9 {
        return None;
    }
    let header = merge_header_band(header, &mut rows, &mut notes);
    let headers = name_headers(&header, &mut notes);
    Some((
        Table {
            headers,
            rows,
            header_rows: notes.header_rows,
        },
        notes,
    ))
}

/// The header of a table read whole: merged with the sub-header rows under it when it
/// is written over two or three rows, which then leave `rows` and are counted.
fn merge_header_band(
    header: Vec<Option<Cell>>,
    rows: &mut Vec<Vec<Option<Cell>>>,
    notes: &mut TableNotes,
) -> Vec<Option<Cell>> {
    let top: Vec<Vec<Option<&str>>> = std::iter::once(&header)
        .chain(rows.iter().take(MAX_HEADER_ROWS))
        .map(|r| {
            r.iter()
                .map(|c| c.as_ref().map(|c| c.value.as_str()))
                .collect()
        })
        .collect();
    let (names, used) = header_band(&top);
    drop(top);
    if used < 2 {
        return header;
    }
    rows.drain(..used - 1);
    notes.header_rows = used - 1;
    names
        .into_iter()
        .map(|n| {
            n.map(|value| Cell {
                value,
                char_start: 0,
                char_end: 0,
            })
        })
        .collect()
}

/// The header names of a table read whole (Markdown, HTML, DOCX), with the sub-header
/// rows under it merged in and taken out of `rows`; returns how many were merged.
pub fn merge_header_rows(headers: &mut Vec<String>, rows: &mut Vec<Vec<Option<Cell>>>) -> usize {
    let header: Vec<Option<Cell>> = headers
        .iter()
        .map(|h| {
            (!h.trim().is_empty()).then(|| Cell {
                value: h.clone(),
                char_start: 0,
                char_end: 0,
            })
        })
        .collect();
    let mut notes = TableNotes::default();
    let merged = merge_header_band(header, rows, &mut notes);
    if notes.header_rows > 0 {
        let width = merged.len().max(headers.len());
        *headers = (0..width)
            .map(|i| {
                merged
                    .get(i)
                    .cloned()
                    .flatten()
                    .map(|c| c.value)
                    .unwrap_or_default()
            })
            .collect();
        for r in rows.iter_mut() {
            r.resize(width, None);
        }
    }
    notes.header_rows
}

/// What a declared CSV/TSV needed to be read, without keeping its rows.
pub fn declared_notes(text: &str) -> Option<TableNotes> {
    let mut csv = CsvRows::open(text)?;
    let mut row = Vec::new();
    while csv.next_row(&mut row) {}
    (csv.rows > 0 && csv.fits()).then_some(csv.notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(t: &Table) -> Vec<Vec<&str>> {
        t.rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|c| c.as_ref().map_or("", |c| c.value.as_str()))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn ragged_rows_are_fitted_and_counted() {
        let text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n,,\n10,11,12,,\n";
        let t = parse_declared(text).unwrap();
        assert_eq!(
            values(&t),
            [
                ["1", "2", "3"],
                ["4", "5", ""],
                ["6", "7", "8"],
                ["10", "11", "12"]
            ]
        );
        let n = declared_notes(text).unwrap();
        assert_eq!((n.short_rows, n.long_rows, n.extra_cells), (1, 1, 1));
        assert_eq!(
            n.warning().unwrap(),
            "table: 1 row shorter than the header, 1 row longer than the header, 1 cell past the last header dropped"
        );
        // An index column without a header shifts every row: not read as a table.
        assert!(parse_declared("a,b\n1,Kim,30\n2,Lee,40\n").is_none());
    }

    #[test]
    fn titles_sep_lines_and_headers() {
        let text = "Sales, 2026\r\n";
        assert!(parse_declared(text).is_none());
        let text =
            "Sales report\n\nsecond line\nname;city;amount;\nKim;Seoul;1,5;\nLee;Busan;2,5;\n";
        let csv = CsvRows::open(text).unwrap();
        assert_eq!(csv.headers, ["name", "city", "amount"]);
        assert_eq!(csv.notes.title_rows, 2);

        let csv = CsvRows::open("\"sep=;\"\nname;name;;name_2\na;b;c;d\n").unwrap();
        assert_eq!(csv.headers, ["name", "name_3", "column_3", "name_2"]);
        let n = &csv.notes;
        assert_eq!(
            (n.sep_lines, n.duplicate_headers, n.blank_headers),
            (1, 1, 1)
        );
        assert!(CsvRows::open("sep=\t\na\tb\n1\t2\n").unwrap().headers.len() == 2);
    }

    #[test]
    fn one_column_lists_keep_commas_and_their_first_line() {
        let t = parse_declared("name\nAcme, Inc.\nBeta\nGamma\n").unwrap();
        assert_eq!(values(&t), [["Acme, Inc."], ["Beta"], ["Gamma"]]);
        let t = parse_declared("name\nAcme, Inc., Ltd\nBeta\nGamma\n").unwrap();
        assert_eq!(t.headers, ["name"]);
        // A title above a two-column table cannot be told from a header.
        assert!(parse_declared("Team list\nname,role\nKim,CTO\n").is_none());
    }

    #[test]
    fn quotes_line_ends_and_offsets() {
        let text = "é,b\r\"x\ny\",  z \r\n\"5\"\" pipe\",\"open\n7,8";
        let t = parse_declared(text).unwrap();
        assert_eq!(
            values(&t),
            [["x\ny", "z"], ["5\" pipe", "\"open"], ["7", "8"]]
        );
        let z = t.rows[0][1].as_ref().unwrap();
        let got: String = text
            .chars()
            .skip(z.char_start)
            .take(z.char_end - z.char_start)
            .collect();
        assert_eq!(got, "z");
        // A cell with a doubled quote spans all of it as written, not a cut-off prefix.
        let q = t.rows[1][0].as_ref().unwrap();
        let got: String = text
            .chars()
            .skip(q.char_start)
            .take(q.char_end - q.char_start)
            .collect();
        assert_eq!(got, "5\"\" pipe");
    }

    #[test]
    fn header_bands_read_the_same_streamed_and_whole() {
        let text = "지역,2023,,2024,\n,매출,이익,매출,이익\n서울,100,10,120,12\n";
        let want = ["지역", "2023 매출", "2023 이익", "2024 매출", "2024 이익"];
        let csv = CsvRows::open(text).unwrap();
        assert_eq!(csv.headers, want);
        assert_eq!(csv.notes.header_rows, 1);
        let t = parse_declared(text).unwrap();
        assert_eq!(
            (t.headers.clone(), t.header_rows),
            (want.map(String::from).to_vec(), 1)
        );
        assert_eq!(values(&t), [["서울", "100", "10", "120", "12"]]);
        let (u, n) = parse_undeclared(text).unwrap();
        assert_eq!(
            (u.headers.clone(), n.header_rows),
            (want.map(String::from).to_vec(), 1)
        );
        assert_eq!(values(&u), values(&t));
        let md = "| 지역 | 2023 | 2023 | 2024 | 2024 |\n|---|---|---|---|---|\n| 지역 | 매출 | 이익 | 매출 | 이익 |\n| 서울 | 100 | 10 | 120 | 12 |";
        let m = super::super::structured::parse_markdown(md)
            .unwrap()
            .tables
            .remove(0);
        assert_eq!(
            (m.headers.clone(), m.header_rows),
            (want.map(String::from).to_vec(), 1)
        );
        assert_eq!(values(&m), values(&t));
        assert_eq!(
            declared_notes(text).unwrap().warning().unwrap(),
            "table: 1 sub-header row merged into the header"
        );
        // A one-row header is read as before.
        let plain = CsvRows::open("부서,이름,직급\n영업부,김철수,과장\n,이영희,대리\n").unwrap();
        assert_eq!((plain.headers.len(), plain.notes.header_rows), (3, 0));
    }

    #[test]
    fn undeclared_text_keeps_the_strict_rule() {
        assert!(parse_undeclared("Alex leads the team.\nHana designs it.\n").is_none());
        assert!(parse_undeclared("a,b\n1,2\n3\n").is_none());
        let text = format!("a,b\n{}x\n", "1,2\n".repeat(12));
        let (t, n) = parse_undeclared(&text).unwrap();
        assert_eq!((t.rows.len(), n.dropped_rows), (12, 1));
    }
}
