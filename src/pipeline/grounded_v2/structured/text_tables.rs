//! Text tables: the tables people paste as plain text, read without a model.
//!
//! Terminals, e-mail bodies, mainframe reports, LLM answers and wikis hold tables as
//! text, not only as Markdown pipe tables: MySQL and ASCII box (`+---+`) output, psql
//! output (`---+---`), Org tables (`|---+---|`), GFM tables without outer pipes
//! (`a | b` over `---|---`), reStructuredText simple (`===  ===`) and grid (`+===+`)
//! tables, and fixed-width columns aligned with spaces. [`find`] finds them all and
//! returns each with its cells at the source's own char offsets: nothing is parsed from
//! a normalized copy, so every fact cites the very characters it was read from.
//!
//! Border and rule lines, `mysql>` prompts and `N rows in set` / `(N rows)` footers are
//! never records. Fixed-width tables are found conservatively: at least three lines (a
//! header and two rows), two columns that every line splits at the same blank columns,
//! a header of short names with letters in them, and no indented code, logs or CSV.

use tracing::debug;

use super::Cell;

/// The shape a text table was written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextTableKind {
    /// `| a | b |` over `|---|---|`.
    Markdown,
    /// MySQL and ASCII box output: `+----+` borders around `| a | b |` rows.
    Grid,
    /// reStructuredText grid: `+---+` borders and a `+===+` line under the header.
    RstGrid,
    /// psql output: ` a | b ` over `---+---`.
    Psql,
    /// GFM without outer pipes: `a | b` over `---|---`.
    Gfm,
    /// Org-mode: `| a | b |` over `|---+---|`.
    Org,
    /// reStructuredText simple: `===  ===` lines set the columns.
    RstSimple,
    /// Columns aligned with spaces (an optional `---  ---` rule under the header).
    FixedWidth,
}

impl TextTableKind {
    /// Every shape, in the order the "Text tables" row of `docs/inputs.md` names them.
    pub const ALL: [TextTableKind; 8] = [
        Self::Grid,
        Self::Psql,
        Self::Org,
        Self::Gfm,
        Self::RstSimple,
        Self::RstGrid,
        Self::FixedWidth,
        Self::Markdown,
    ];

    /// The name the result's warnings and `docs/inputs.md` use.
    pub fn label(self) -> &'static str {
        match self {
            Self::Markdown => "Markdown pipe",
            Self::Grid => "ASCII box/MySQL",
            Self::RstGrid => "reST grid",
            Self::Psql => "psql",
            Self::Gfm => "GFM without outer pipes",
            Self::Org => "Org",
            Self::RstSimple => "reST simple",
            Self::FixedWidth => "fixed-width",
        }
    }
}

/// One line of a text: where it starts (in chars) and its text without `\r`.
#[derive(Debug, Clone, Copy)]
pub struct Line<'t> {
    pub off: usize,
    pub text: &'t str,
}

/// The lines of `text`, split on `\n`, with their char offsets.
pub fn split_lines(text: &str) -> Vec<Line<'_>> {
    let mut off = 0usize;
    text.split('\n')
        .map(|raw| {
            let at = off;
            off += if raw.is_ascii() {
                raw.len()
            } else {
                raw.chars().count()
            } + 1;
            Line {
                off: at,
                text: raw.strip_suffix('\r').unwrap_or(raw),
            }
        })
        .collect()
}

/// One table found in a text.
#[derive(Debug, Clone)]
pub struct TextTable {
    pub kind: TextTableKind,
    /// First line of the table, a top border included (0-based).
    pub first: usize,
    /// Last line of the table, a bottom border included.
    pub last: usize,
    pub headers: Vec<String>,
    /// Data rows, each as wide as `headers`; an empty cell is `None`.
    pub rows: Vec<Vec<Option<Cell>>>,
    /// Border and rule lines inside the table, which hold no record.
    pub borders: usize,
    /// Cells written over several lines (a grid row) of which only the first line was
    /// read, so the value is the source's own text.
    pub cut_cells: usize,
}

impl TextTable {
    /// True when the table has a header of two columns or more and a row.
    pub fn usable(&self) -> bool {
        self.headers.len() >= 2 && !self.rows.is_empty()
    }
}

/// A cell of `seg`, which starts at char `at` of the text: its trimmed value and offsets.
fn cell(seg: &str, at: usize) -> Cell {
    let lead = seg.chars().take_while(|c| c.is_whitespace()).count();
    let value = seg.trim().to_string();
    let start = at + lead;
    Cell {
        char_end: start + value.chars().count(),
        char_start: start,
        value,
    }
}

/// The cells of a row split on unescaped `|`. A blank segment before the first pipe
/// (`| a | b |`) or after the last is an outer pipe, not a cell; a row without outer pipes
/// (`a | b`) keeps its first and last segments, blank or not.
fn pipe_cells(line: &str, off: usize) -> Vec<Cell> {
    let t = line.trim();
    let outer_left = t.starts_with('|');
    let outer_right = t.ends_with('|') && !t.ends_with("\\|") && t.len() > 1;
    let mut cells = Vec::new();
    let (mut seg_byte, mut seg_char) = (0usize, 0usize);
    let mut first = true;
    let mut prev = '\0';
    for (ci, (bi, c)) in line.char_indices().enumerate() {
        if c == '|' && prev != '\\' {
            if !(first && outer_left) {
                cells.push(cell(&line[seg_byte..bi], off + seg_char));
            }
            first = false;
            seg_byte = bi + 1;
            seg_char = ci + 1;
        }
        prev = c;
    }
    if !outer_right {
        cells.push(cell(&line[seg_byte..], off + seg_char));
    }
    cells
}

/// The cells of a row cut at char columns `cols` (each a start and an end); with
/// `open_end` the last column runs to the end of the line.
fn positional_cells(line: &str, off: usize, cols: &[(usize, usize)], open_end: bool) -> Vec<Cell> {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let byte_at = |c: usize| chars.get(c).map_or(line.len(), |(b, _)| *b);
    cols.iter()
        .enumerate()
        .map(|(k, &(s, e))| {
            let e = if open_end && k + 1 == cols.len() {
                chars.len()
            } else {
                e
            };
            let (s, e) = (s.min(chars.len()), e.min(chars.len()));
            cell(&line[byte_at(s)..byte_at(e.max(s))], off + s)
        })
        .collect()
}

fn non_empty(cells: Vec<Cell>) -> Vec<Option<Cell>> {
    cells
        .into_iter()
        .map(|c| (!c.value.is_empty()).then_some(c))
        .collect()
}

// ---------------------------------------------------------------------------------------
// Rule lines
// ---------------------------------------------------------------------------------------

/// The `|---|---|` row of a Markdown pipe table.
pub fn is_markdown_separator(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|')
        && t.contains('-')
        && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

/// A grid border `+----+------+` (`=` in a reST header line): `Some(true)` for `+===+`.
fn grid_border(line: &str) -> Option<bool> {
    let t = line.trim();
    if t.len() < 3 || !t.starts_with('+') || !t.ends_with('+') {
        return None;
    }
    let mut double = true;
    for seg in t[1..t.len() - 1].split('+') {
        if seg.is_empty() || !seg.chars().all(|c| matches!(c, '-' | '=' | ':')) {
            return None;
        }
        if seg.contains('-') {
            double = false;
        } else if !seg.contains('=') {
            return None;
        }
    }
    Some(double)
}

/// The char columns of `+` in a grid border, as the cells between them.
fn border_columns(line: &str) -> Vec<(usize, usize)> {
    let plus: Vec<usize> = line
        .chars()
        .enumerate()
        .filter(|(_, c)| *c == '+')
        .map(|(i, _)| i)
        .collect();
    plus.windows(2).map(|w| (w[0] + 1, w[1])).collect()
}

/// An Org hline `|---+---|`, or a Markdown separator inside a pipe-bordered table.
fn is_pipe_rule(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|')
        && t.contains('-')
        && t.chars()
            .all(|c| matches!(c, '|' | '-' | '+' | ':' | '=' | ' ' | '\t'))
}

/// A rule of a table without outer pipes: psql `----+----` or GFM `---|---`, with its
/// column count.
fn bare_rule(line: &str) -> Option<(usize, bool)> {
    let t = line.trim();
    if t.starts_with('|')
        || !t.contains('-')
        || !t.chars().all(|c| matches!(c, '-' | '+' | '|' | ':' | ' '))
    {
        return None;
    }
    let psql = t.contains('+');
    let sep = if psql { '+' } else { '|' };
    if psql && t.contains('|') {
        return None;
    }
    let t = t.trim_end_matches('|');
    let cols = t.split(sep).count();
    (cols >= 2 && t.split(sep).all(|s| s.contains('-'))).then_some((cols, psql))
}

/// The char columns of the runs of `mark` in a rule made of `mark` and spaces only
/// (`=====  ======`), when there are two runs or more.
fn run_columns(line: &str, mark: char) -> Option<Vec<(usize, usize)>> {
    if !line.contains(mark) || !line.chars().all(|c| c == mark || c == ' ') {
        return None;
    }
    let mut cols = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in line.chars().enumerate() {
        match (c == mark, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                cols.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        cols.push((s, line.chars().count()));
    }
    (cols.len() >= 2).then_some(cols)
}

// ---------------------------------------------------------------------------------------
// Prompts and footers
// ---------------------------------------------------------------------------------------

/// A database shell's prompt line: `mysql> ...`, `MariaDB [db]> ...`, `postgres=# ...`,
/// `sqlite> ...` or a continuation `    -> ...`.
fn is_prompt(t: &str) -> bool {
    if t.starts_with("mysql>")
        || t.starts_with("sqlite>")
        || t.starts_with("-> ")
        || t == "->"
        || (t.starts_with("MariaDB [") && t.contains("]>"))
    {
        return true;
    }
    // psql: `name=#`, `name=>`, `name-#`, `name(#` and the like.
    let head = t.split_whitespace().next().unwrap_or("");
    let b = head.as_bytes();
    b.len() >= 3
        && matches!(b[b.len() - 1], b'#' | b'>')
        && matches!(b[b.len() - 2], b'=' | b'-' | b'(' | b'\'' | b'"')
        && b[..b.len() - 2]
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// A database shell's footer: `2 rows in set (0.00 sec)`, `Empty set`, `(2 rows)`,
/// `Query OK, 1 row affected`, `Bye`.
fn is_footer(t: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if let Some(inner) = t.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        if let Some((n, w)) = inner.split_once(' ') {
            return digits(n) && matches!(w, "row" | "rows");
        }
    }
    if let Some((n, rest)) = t.split_once(' ') {
        if digits(n) && (rest.starts_with("rows in set") || rest.starts_with("row in set")) {
            return true;
        }
    }
    t.starts_with("Empty set") || t.starts_with("Query OK, ") || t == "Bye"
}

/// A line a database shell prints around a table: a prompt or a footer.
pub fn is_chrome(line: &str) -> bool {
    let t = line.trim();
    !t.is_empty() && (is_prompt(t) || is_footer(t))
}

// ---------------------------------------------------------------------------------------
// Matchers: each reads the table that starts at line `i`, or `None`
// ---------------------------------------------------------------------------------------

/// `| a | b |` over `|---|---|`, read as the Markdown reader always has: the table
/// holds every `|` line under the separator, usable or not.
fn markdown_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    let l = lines[i];
    if !l.text.trim_start().starts_with('|')
        || !lines
            .get(i + 1)
            .is_some_and(|n| is_markdown_separator(n.text))
    {
        return None;
    }
    let row = |l: Line<'_>| {
        let lead = l.text.chars().take_while(|c| c.is_whitespace()).count();
        super::split_md_row(l.text.trim_start(), l.off + lead)
    };
    let headers: Vec<String> = row(l).into_iter().map(|c| c.value).collect();
    let mut rows = Vec::new();
    let mut j = i + 2;
    while j < lines.len() && lines[j].text.trim_start().starts_with('|') {
        let mut cells = non_empty(row(lines[j]));
        cells.resize(headers.len(), None);
        rows.push(cells);
        j += 1;
    }
    Some(TextTable {
        kind: TextTableKind::Markdown,
        first: i,
        last: j - 1,
        headers,
        rows,
        borders: 1,
        cut_cells: 0,
    })
}

/// The cells of a grid content line: cut at the border's `+` columns when the line has
/// `|` at each of them (a value may hold `|`), else split on `|` (wide characters shift
/// the columns).
fn grid_cells(l: Line<'_>, cols: &[(usize, usize)]) -> Option<Vec<Cell>> {
    let chars: Vec<char> = l.text.chars().collect();
    let aligned = cols.first().is_some_and(|c| c.0 >= 1)
        && chars.get(cols[0].0 - 1) == Some(&'|')
        && cols.iter().all(|c| chars.get(c.1) == Some(&'|'))
        && chars.len() == cols.last().map_or(0, |c| c.1) + 1;
    let cells = if aligned {
        positional_cells(l.text, l.off, cols, false)
    } else {
        pipe_cells(l.text, l.off)
    };
    (cells.len() == cols.len()).then_some(cells)
}

/// MySQL and ASCII box output, and reST grid tables: `+---+` borders, the header between
/// the first border and the next (a `+===+` line in reST), rows below. Rows parted by
/// borders are one row each; a row written over several lines keeps its first line.
fn grid_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    grid_border(lines[i].text)?;
    let cols = border_columns(lines[i].text.trim_end());
    if cols.len() < 2 {
        return None;
    }
    let is_content = |t: &str| {
        let t = t.trim();
        t.len() >= 2 && t.starts_with('|') && t.ends_with('|')
    };
    // Borders (with `double`) and content lines, up to the last border.
    let mut j = i;
    let mut last_border = i;
    while j < lines.len() {
        let t = lines[j].text;
        if grid_border(t).is_some() {
            last_border = j;
        } else if !is_content(t) {
            break;
        }
        j += 1;
    }
    let span = i..=last_border;
    let borders: Vec<(usize, bool)> = span
        .clone()
        .filter_map(|k| grid_border(lines[k].text).map(|d| (k, d)))
        .collect();
    let double = borders.iter().find(|(_, d)| *d).map(|(k, _)| *k);
    // The header ends at the `+===+` line, else at the first border after content.
    let header_end = double.or_else(|| {
        borders
            .iter()
            .map(|(k, _)| *k)
            .find(|&k| k > i && !is_grid_border_line(lines, k - 1))
    })?;
    if header_end == last_border {
        debug!(line = i, "grid table has a header and no rows; not a table");
        return None;
    }
    let header_lines: Vec<usize> = (i + 1..header_end).collect();
    if header_lines.is_empty() {
        return None;
    }
    let mut headers = vec![String::new(); cols.len()];
    for &k in &header_lines {
        for (h, c) in headers.iter_mut().zip(grid_cells(lines[k], &cols)?) {
            if !c.value.is_empty() {
                if !h.is_empty() {
                    h.push(' ');
                }
                h.push_str(&c.value);
            }
        }
    }
    // Borders between rows: each run of content lines between two borders is one row.
    let parted = borders
        .iter()
        .any(|(k, _)| *k > header_end && *k < last_border);
    let mut rows: Vec<Vec<Option<Cell>>> = Vec::new();
    let mut cut_cells = 0usize;
    let mut group: Vec<Vec<Cell>> = Vec::new();
    let mut flush = |group: &mut Vec<Vec<Cell>>, rows: &mut Vec<Vec<Option<Cell>>>| {
        if group.is_empty() {
            return;
        }
        let mut row: Vec<Option<Cell>> = vec![None; cols.len()];
        for line_cells in group.drain(..) {
            for (slot, c) in row.iter_mut().zip(line_cells) {
                if c.value.is_empty() {
                    continue;
                }
                if slot.is_some() {
                    cut_cells += 1;
                } else {
                    *slot = Some(c);
                }
            }
        }
        rows.push(row);
    };
    for k in header_end + 1..last_border {
        let l = lines[k];
        if grid_border(l.text).is_some() {
            flush(&mut group, &mut rows);
            continue;
        }
        let cells = grid_cells(l, &cols)?;
        if parted {
            group.push(cells);
        } else {
            rows.push(non_empty(cells));
        }
    }
    flush(&mut group, &mut rows);
    let kind = if double.is_some() {
        TextTableKind::RstGrid
    } else {
        TextTableKind::Grid
    };
    Some(TextTable {
        kind,
        first: i,
        last: last_border,
        headers,
        rows,
        borders: borders.len(),
        cut_cells,
    })
}

fn is_grid_border_line(lines: &[Line<'_>], k: usize) -> bool {
    grid_border(lines[k].text).is_some()
}

/// Org tables (`|---+---|` under the header) and pipe tables with a top border: the
/// first content line is the header, a rule follows it, and every `|` line below that is
/// not a rule is a row.
fn org_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    if !lines[i].text.trim_start().starts_with('|') {
        return None;
    }
    let mut j = i;
    while j < lines.len() && lines[j].text.trim_start().starts_with('|') {
        j += 1;
    }
    let block = &lines[i..j];
    let header = block.iter().position(|l| !is_pipe_rule(l.text))?;
    // Top rules only above the header, then one rule right under it.
    if !block.get(header + 1).is_some_and(|l| is_pipe_rule(l.text)) {
        return None;
    }
    let headers: Vec<String> = pipe_cells(block[header].text, block[header].off)
        .into_iter()
        .map(|c| c.value)
        .collect();
    let mut rows = Vec::new();
    let mut borders = header;
    for l in &block[header + 1..] {
        if is_pipe_rule(l.text) {
            borders += 1;
            continue;
        }
        let mut cells = non_empty(pipe_cells(l.text, l.off));
        cells.resize(headers.len(), None);
        rows.push(cells);
    }
    let org = block
        .iter()
        .any(|l| is_pipe_rule(l.text) && l.text.contains('+'));
    let t = TextTable {
        kind: if org {
            TextTableKind::Org
        } else {
            TextTableKind::Markdown
        },
        first: i,
        last: j - 1,
        headers,
        rows,
        borders,
        cut_cells: 0,
    };
    t.usable().then_some(t)
}

/// psql output (` a | b ` over `---+---`) and GFM tables without outer pipes (`a | b`
/// over `---|---`): rows are the `|` lines below, up to a blank line or a footer.
fn bare_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    let l = lines[i];
    let t = l.text.trim();
    if !t.contains('|') || t.starts_with('|') || bare_rule(t).is_some() {
        return None;
    }
    let (cols, psql) = bare_rule(lines.get(i + 1)?.text)?;
    let headers: Vec<String> = pipe_cells(l.text, l.off)
        .into_iter()
        .map(|c| c.value)
        .collect();
    if headers.len() != cols || headers.iter().any(String::is_empty) {
        debug!(
            line = i,
            header = headers.len(),
            rule = cols,
            "pipe header and rule disagree on columns; not a table"
        );
        return None;
    }
    let mut rows = Vec::new();
    let mut j = i + 2;
    while j < lines.len() {
        let r = lines[j].text;
        if r.trim().is_empty() || !r.contains('|') || is_chrome(r) {
            break;
        }
        let mut cells = non_empty(pipe_cells(r, lines[j].off));
        if cells.len() > cols {
            if psql {
                break;
            }
            // GFM ignores cells past the header's.
            cells.truncate(cols);
        }
        cells.resize(cols, None);
        rows.push(cells);
        j += 1;
    }
    let t = TextTable {
        kind: if psql {
            TextTableKind::Psql
        } else {
            TextTableKind::Gfm
        },
        first: i,
        last: j - 1,
        headers,
        rows,
        borders: 1,
        cut_cells: 0,
    };
    t.usable().then_some(t)
}

/// reST simple tables: `===  ===` lines above the header, under it and under the last
/// row; their runs of `=` set the columns (the last runs to the line end).
fn rst_simple_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    let cols = run_columns(lines[i].text.trim_end(), '=')?;
    let same = |k: usize| {
        lines
            .get(k)
            .and_then(|l| run_columns(l.text.trim_end(), '='))
            .is_some_and(|c| c.iter().map(|x| x.0).eq(cols.iter().map(|x| x.0)))
    };
    let mid = (i + 1..lines.len()).find(|&k| same(k))?;
    let end = (mid + 1..lines.len()).find(|&k| same(k))?;
    if mid == i + 1 || end == mid + 1 {
        return None;
    }
    let mut headers = vec![String::new(); cols.len()];
    for l in &lines[i + 1..mid] {
        if l.text.trim().is_empty() {
            return None;
        }
        if run_columns(l.text.trim_end(), '-').is_some() {
            continue;
        }
        for (h, c) in headers
            .iter_mut()
            .zip(positional_cells(l.text, l.off, &cols, true))
        {
            if !c.value.is_empty() {
                if !h.is_empty() {
                    h.push(' ');
                }
                h.push_str(&c.value);
            }
        }
    }
    let mut rows = Vec::new();
    let mut borders = 3usize;
    for l in &lines[mid + 1..end] {
        if l.text.trim().is_empty() {
            continue;
        }
        if run_columns(l.text.trim_end(), '-').is_some() {
            borders += 1;
            continue;
        }
        rows.push(non_empty(positional_cells(l.text, l.off, &cols, true)));
    }
    let t = TextTable {
        kind: TextTableKind::RstSimple,
        first: i,
        last: end,
        headers,
        rows,
        borders,
        cut_cells: 0,
    };
    t.usable().then_some(t)
}

/// A header cell of a fixed-width table: a short name with a letter in it, not a key of
/// a `key: value` list, a sentence, a number or code.
fn is_column_name(h: &str) -> bool {
    !h.is_empty()
        && h.chars().count() <= 40
        && h.split_whitespace().count() <= 4
        && h.chars().any(char::is_alphabetic)
        && !h.ends_with([':', ',', '.', '!', '?', ';'])
        && !h.contains(['=', ';', '{', '}', '<', '>', '"', '`', '|', '\\'])
}

/// Data rows, each a cell per column.
type Rows = Vec<Vec<Option<Cell>>>;

/// The cells of the rows of a fixed-width block at `cols`, when its header is column
/// names and every row has two values or more.
fn fixed_table(
    lines: &[Line<'_>],
    header: usize,
    body: std::ops::Range<usize>,
    cols: &[(usize, usize)],
) -> Option<(Vec<String>, Rows)> {
    let h = lines[header];
    let headers: Vec<String> = positional_cells(h.text, h.off, cols, true)
        .into_iter()
        .map(|c| c.value)
        .collect();
    if !headers.iter().all(|h| is_column_name(h)) {
        debug!(
            line = header,
            ?headers,
            "fixed-width header is not column names; not a table"
        );
        return None;
    }
    let mut rows = Vec::with_capacity(body.len());
    let mut words = 0usize;
    let mut cells_n = 0usize;
    for l in &lines[body] {
        let row = non_empty(positional_cells(l.text, l.off, cols, true));
        let filled: Vec<&Cell> = row.iter().flatten().collect();
        if filled.len() < 2 {
            debug!(
                line = header,
                "fixed-width row with fewer than two values; not a table"
            );
            return None;
        }
        cells_n += filled.len();
        words += filled
            .iter()
            .map(|c| c.value.split_whitespace().count())
            .sum::<usize>();
        rows.push(row);
    }
    // Cells of many words are sentences cut at aligned spaces, not values.
    if words > cells_n * 3 {
        debug!(
            line = header,
            words, cells_n, "fixed-width cells read as prose; not a table"
        );
        return None;
    }
    Some((headers, rows))
}

/// A header over a `----  -----` rule (SQL*Plus, sqlcmd): the rule's dash runs set the
/// columns; rows run to a blank line.
fn dashed_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    let l = lines[i];
    if l.text.trim().is_empty() || l.text.contains(['|', '\t']) {
        return None;
    }
    let cols = run_columns(lines.get(i + 1)?.text.trim_end(), '-')?;
    let mut j = i + 2;
    while j < lines.len() && !lines[j].text.trim().is_empty() && !is_chrome(lines[j].text) {
        j += 1;
    }
    if j == i + 2 {
        return None;
    }
    let (headers, rows) = fixed_table(lines, i, i + 2..j, &cols)?;
    Some(TextTable {
        kind: TextTableKind::FixedWidth,
        first: i,
        last: j - 1,
        headers,
        rows,
        borders: 1,
        cut_cells: 0,
    })
}

/// True for a fence line of a Markdown code block.
fn is_fence(t: &str) -> bool {
    let t = t.trim_start();
    t.starts_with("```") || t.starts_with("~~~")
}

/// Columns aligned with spaces and no rule: a paragraph (blank lines or fences around it)
/// of three lines or more whose every line is blank at the same char columns, two or
/// more wide, that part it into two columns or more; the header is column names and
/// every row has two values. Indented code, tabs and pipes are never read this way.
fn fixed_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    // A paragraph start, or the line under an intro (`Staff:`) or a heading.
    if i > 0 {
        let prev = lines[i - 1].text.trim();
        if !prev.is_empty() && !is_fence(prev) && !prev.ends_with(':') && !prev.starts_with('#') {
            return None;
        }
    }
    let mut j = i;
    while j < lines.len() && !lines[j].text.trim().is_empty() && !is_fence(lines[j].text) {
        j += 1;
    }
    if j - i < 3 {
        return None;
    }
    let block = &lines[i..j];
    if !block.iter().any(|l| l.text.trim().contains("  "))
        || block.iter().any(|l| l.text.contains(['\t', '|']))
    {
        return None;
    }
    let indent = block
        .iter()
        .map(|l| l.text.chars().take_while(|c| *c == ' ').count())
        .min()
        .unwrap_or(0);
    if indent >= 4 {
        debug!(
            line = i,
            "indented block; read as code, not a fixed-width table"
        );
        return None;
    }
    let width = block.iter().map(|l| l.text.chars().count()).max()?;
    let mut blank = vec![true; width];
    for l in block {
        for (p, c) in l.text.chars().enumerate() {
            if c != ' ' {
                blank[p] = false;
            }
        }
    }
    // Inner runs of blank columns two wide or more part the columns.
    let mut cols = Vec::new();
    let mut start = indent;
    let mut p = indent;
    while p < width {
        if blank[p] {
            let s = p;
            while p < width && blank[p] {
                p += 1;
            }
            if p < width && p - s >= 2 && s > start {
                cols.push((start, s));
                start = p;
            }
        } else {
            p += 1;
        }
    }
    cols.push((start, width));
    if cols.len() < 2 {
        return None;
    }
    let (headers, rows) = fixed_table(lines, i, i + 1..j, &cols)?;
    Some(TextTable {
        kind: TextTableKind::FixedWidth,
        first: i,
        last: j - 1,
        headers,
        rows,
        borders: 0,
        cut_cells: 0,
    })
}

/// The table that starts at line `i`, tried shape by shape, cheapest test first. A
/// Markdown table is returned usable or not (its lines are a table either way); the
/// other shapes only when usable.
pub fn table_at(lines: &[Line<'_>], i: usize) -> Option<TextTable> {
    let t = lines[i].text.trim_start();
    let first = t.chars().next()?;
    let found = match first {
        '|' => markdown_at(lines, i).or_else(|| org_at(lines, i)),
        '+' => grid_at(lines, i),
        '=' => rst_simple_at(lines, i),
        _ => None,
    };
    let found = found
        .or_else(|| bare_at(lines, i))
        .or_else(|| dashed_at(lines, i))
        .or_else(|| fixed_at(lines, i));
    if let Some(t) = &found {
        if t.kind != TextTableKind::Markdown {
            debug!(
                kind = t.kind.label(),
                line = t.first,
                columns = t.headers.len(),
                rows = t.rows.len(),
                "text table found"
            );
        }
    }
    found
}

/// Every table of `text`'s lines, in order, none overlapping.
pub fn find(lines: &[Line<'_>]) -> Vec<TextTable> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        match table_at(lines, i) {
            Some(t) => {
                i = t.last + 1;
                out.push(t);
            }
            None => i += 1,
        }
    }
    out
}

/// The lines around the tables that a database shell printed (prompts above a table,
/// footers and prompts below it, blank lines between), which hold no record and no prose.
pub fn chrome_lines(lines: &[Line<'_>], tables: &[TextTable]) -> Vec<usize> {
    let mut out = Vec::new();
    for t in tables {
        let mut k = t.first;
        while k > 0 {
            k -= 1;
            let s = lines[k].text;
            if s.trim().is_empty() {
                continue;
            }
            if !is_chrome(s) {
                break;
            }
            out.push(k);
        }
        for (k, l) in lines.iter().enumerate().skip(t.last + 1) {
            if l.text.trim().is_empty() {
                continue;
            }
            if !is_chrome(l.text) || tables.iter().any(|o| o.first == k) {
                break;
            }
            out.push(k);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// What reading the text tables of `text` did, for the result's warnings: the shapes read
/// other than Markdown pipe tables, with counts, and the lines skipped that hold no record.
/// `None` when the text holds no such table, or (without `in_prose`) when prose lies
/// beside them, which a model reads whole.
pub fn summary(text: &str, in_prose: bool) -> Option<String> {
    if !may_hold(text) {
        return None;
    }
    let lines = split_lines(text);
    let tables: Vec<TextTable> = find(&lines).into_iter().filter(|t| t.usable()).collect();
    if tables.iter().all(|t| t.kind == TextTableKind::Markdown) {
        return None;
    }
    if !in_prose && has_prose(&lines, &tables) {
        return None;
    }
    let mut kinds: std::collections::BTreeMap<TextTableKind, usize> = Default::default();
    for t in &tables {
        *kinds.entry(t.kind).or_default() += 1;
    }
    let list: Vec<String> = kinds
        .iter()
        .map(|(k, n)| format!("{n} {}", k.label()))
        .collect();
    let borders: usize = tables.iter().map(|t| t.borders).sum();
    let chrome = chrome_lines(&lines, &tables).len();
    let cut: usize = tables.iter().map(|t| t.cut_cells).sum();
    let n = tables.len();
    let mut w = format!(
        "text tables: read {n} table{} ({}); skipped {borders} border line{} and {chrome} prompt or footer line{}",
        if n == 1 { "" } else { "s" },
        list.join(", "),
        if borders == 1 { "" } else { "s" },
        if chrome == 1 { "" } else { "s" },
    );
    if cut > 0 {
        w.push_str(&format!(
            "; {cut} multi-line cell{} kept only {} first line",
            if cut == 1 { "" } else { "s" },
            if cut == 1 { "its" } else { "their" }
        ));
    }
    Some(w)
}

/// True when a line outside `tables` is prose: not blank, not a `#` heading, not a
/// prompt or footer around a table.
fn has_prose(lines: &[Line<'_>], tables: &[TextTable]) -> bool {
    let chrome = chrome_lines(lines, tables);
    let mut t = tables.iter().peekable();
    let mut i = 0usize;
    while i < lines.len() {
        if let Some(tb) = t.next_if(|tb| tb.first == i) {
            i = tb.last + 1;
            continue;
        }
        let s = lines[i].text.trim();
        if !s.is_empty() && !s.starts_with('#') && chrome.binary_search(&i).is_err() {
            return true;
        }
        i += 1;
    }
    false
}

/// A cheap test, with no parsing of rows, that `text` may hold a text table: a rule or
/// border line of some shape, or a paragraph of three lines or more with a double space.
pub fn may_hold(text: &str) -> bool {
    let mut run = 0usize;
    let mut spaced = false;
    for l in text.lines() {
        let t = l.trim();
        if t.is_empty() {
            if run >= 3 && spaced {
                return true;
            }
            run = 0;
            spaced = false;
            continue;
        }
        let rule = match t.as_bytes()[0] {
            b'|' => is_markdown_separator(t) || is_pipe_rule(t),
            b'+' => grid_border(t).is_some(),
            b'=' => run_columns(t, '=').is_some(),
            b'-' | b':' => bare_rule(t).is_some() || run_columns(t, '-').is_some(),
            _ => false,
        };
        if rule {
            return true;
        }
        run += 1;
        spaced |= t.contains("  ");
    }
    run >= 3 && spaced
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_in(text: &str) -> Vec<TextTable> {
        find(&split_lines(text))
            .into_iter()
            .filter(TextTable::usable)
            .collect()
    }

    fn slice(text: &str, c: &Cell) -> String {
        text.chars()
            .skip(c.char_start)
            .take(c.char_end - c.char_start)
            .collect()
    }

    /// The (name, dept) of every row, checked against the source at each cell's offsets.
    fn names(text: &str, t: &TextTable) -> Vec<(String, String)> {
        let n = t
            .headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case("name"))
            .unwrap();
        let d = t
            .headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case("dept"))
            .unwrap();
        t.rows
            .iter()
            .map(|r| {
                let (a, b) = (r[n].as_ref().unwrap(), r[d].as_ref().unwrap());
                assert_eq!(slice(text, a), a.value);
                assert_eq!(slice(text, b), b.value);
                (a.value.clone(), b.value.clone())
            })
            .collect()
    }

    fn expect() -> Vec<(String, String)> {
        vec![
            ("Kim Minsu".into(), "Sales".into()),
            ("Lee Jiyoung".into(), "Engineering".into()),
        ]
    }

    #[test]
    fn mysql_output_without_prompt_or_footer() {
        let text = "mysql> SELECT * FROM emp;\n+----+-------------+-------------+\n| id | name        | dept        |\n+----+-------------+-------------+\n|  1 | Kim Minsu   | Sales       |\n|  2 | Lee Jiyoung | Engineering |\n+----+-------------+-------------+\n2 rows in set (0.00 sec)\n";
        let lines = split_lines(text);
        let t = find_in(text);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].kind, TextTableKind::Grid);
        assert_eq!((t[0].first, t[0].last, t[0].borders), (1, 6, 3));
        assert_eq!(t[0].headers, vec!["id", "name", "dept"]);
        assert_eq!(names(text, &t[0]), expect());
        // `Kim Minsu` sits on line 5 (1-based) at chars 138..147.
        let c = t[0].rows[0][1].as_ref().unwrap();
        assert_eq!((c.char_start, c.char_end), (138, 147));
        assert_eq!(chrome_lines(&lines, &t), vec![0, 7]);
    }

    #[test]
    fn psql_gfm_org_and_rst_shapes() {
        let psql = " id |    name     |    dept\n----+-------------+-------------\n  1 | Kim Minsu   | Sales\n  2 | Lee Jiyoung | Engineering\n(2 rows)\n";
        let t = find_in(psql);
        assert_eq!(t[0].kind, TextTableKind::Psql);
        assert_eq!(names(psql, &t[0]), expect());
        assert_eq!(chrome_lines(&split_lines(psql), &t), vec![4]);

        let gfm =
            "id | name | dept\n---|---|---\n1 | Kim Minsu | Sales\n2 | Lee Jiyoung | Engineering\n";
        let t = find_in(gfm);
        assert_eq!(t[0].kind, TextTableKind::Gfm);
        assert_eq!(names(gfm, &t[0]), expect());

        let org = "| id | name        | dept        |\n|----+-------------+-------------|\n|  1 | Kim Minsu   | Sales       |\n|  2 | Lee Jiyoung | Engineering |\n";
        let t = find_in(org);
        assert_eq!(t[0].kind, TextTableKind::Org);
        assert_eq!(names(org, &t[0]), expect());

        let rst = "=====  ===========  ===========\nid     name         dept\n=====  ===========  ===========\n1      Kim Minsu    Sales\n2      Lee Jiyoung  Engineering\n=====  ===========  ===========\n";
        let t = find_in(rst);
        assert_eq!(t[0].kind, TextTableKind::RstSimple);
        assert_eq!(names(rst, &t[0]), expect());

        let grid = "+----+-------------+-------------+\n| id | name        | dept        |\n+====+=============+=============+\n| 1  | Kim Minsu   | Sales       |\n+----+-------------+-------------+\n| 2  | Lee Jiyoung | Engineering |\n|    |             | (Seoul)     |\n+----+-------------+-------------+\n";
        let t = find_in(grid);
        assert_eq!(t[0].kind, TextTableKind::RstGrid);
        assert_eq!(names(grid, &t[0]), expect());
        assert_eq!(t[0].cut_cells, 1);
    }

    #[test]
    fn fixed_width_columns_and_dashed_rule() {
        let fixed = "ID   NAME          DEPT          SALARY\n1    Kim Minsu     Sales         5000\n2    Lee Jiyoung   Engineering   6000\n";
        let t = find_in(fixed);
        assert_eq!(t[0].kind, TextTableKind::FixedWidth);
        assert_eq!(t[0].headers, vec!["ID", "NAME", "DEPT", "SALARY"]);
        assert_eq!(names(fixed, &t[0]), expect());

        let dashed = "id  name         dept\n--  -----------  -----------\n1   Kim Minsu    Sales\n2   Lee Jiyoung  Engineering\n";
        let t = find_in(dashed);
        assert_eq!(t[0].kind, TextTableKind::FixedWidth);
        assert_eq!(names(dashed, &t[0]), expect());
    }

    #[test]
    fn prose_code_logs_numbers_and_csv_are_not_tables() {
        let cases = [
            // A paragraph whose words happen to line up.
            "The team met on Monday  to plan the launch of the new product.\nEveryone agreed that  the schedule was tight but doable here.\nWe will meet again on  Friday to review the progress made so far.\n",
            // Indented code.
            "Example:\n\n    let a  = 1;\n    let bb = 2;\n    let c  = 3;\n",
            // An access log.
            "127.0.0.1 - - [10/Oct/2000:13:55:36 -0700] \"GET /a.gif HTTP/1.0\" 200 2326\n127.0.0.1 - - [10/Oct/2000:13:55:37 -0700] \"GET /b.gif HTTP/1.0\" 200 2326\n127.0.0.1 - - [10/Oct/2000:13:55:38 -0700] \"GET /c.gif HTTP/1.0\" 404 0\n",
            // A syslog with padded days.
            "Dec  7 10:00:01 host sshd[1]: Accepted password for root from 10.0.0.1\nDec  7 10:00:02 host sshd[1]: session opened for user root by nobody\nDec  7 10:00:03 host cron[2]: job started for the nightly backup run\n",
            // Numbers only.
            "1    2    3\n4    5    6\n7    8    9\n",
            // CSV.
            "name,dept\nKim Minsu,Sales\nLee Jiyoung,Engineering\n",
            // A key: value list.
            "Name:     Kim Minsu\nDept:     Sales\nSalary:   5000\n",
        ];
        for text in cases {
            assert!(find_in(text).is_empty(), "read as a table: {text}");
            assert!(summary(text, true).is_none(), "{text}");
        }
    }

    #[test]
    fn summary_names_shapes_and_skipped_lines() {
        let text = "mysql> SELECT 1;\n+----+------+\n| id | name |\n+----+------+\n|  1 | Kim  |\n+----+------+\n1 row in set (0.00 sec)\n";
        assert_eq!(
            summary(text, false).unwrap(),
            "text tables: read 1 table (1 ASCII box/MySQL); skipped 3 border lines and 2 prompt or footer lines"
        );
        // Markdown pipe tables alone say nothing new.
        assert!(summary("| a | b |\n|---|---|\n| 1 | 2 |\n", true).is_none());
        // Beside prose, only the offline carving reads them.
        let mail = format!("Hi team,\n\n{text}\nThanks.\n");
        assert!(summary(&mail, false).is_none());
        assert!(summary(&mail, true).is_some());
    }

    #[test]
    fn prompts_and_footers() {
        for s in [
            "mysql> SELECT 1;",
            "    -> FROM t;",
            "MariaDB [db]> SELECT 1;",
            "postgres=# SELECT 1;",
            "shop=> select 1;",
            "2 rows in set (0.00 sec)",
            "1 row in set",
            "Empty set (0.00 sec)",
            "(2 rows)",
            "(1 row)",
        ] {
            assert!(is_chrome(s), "{s}");
        }
        for s in ["Kim Minsu", "(two rows)", "x = 1", "12 rows of data"] {
            assert!(!is_chrome(s), "{s}");
        }
    }
}
