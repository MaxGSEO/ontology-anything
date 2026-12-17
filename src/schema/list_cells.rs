//! List cells: one table cell that holds several values, as sheets write them (`Alice Kim,
//! Bob Lee`, `rust|cli`, `a; b`, a line break inside a cell, `가、나`, `A／B`).
//!
//! A column is read as a list column only when its own values prove it
//! ([`column_separator`]): at least two cells hold the separator, every piece is a short
//! name, and a piece comes back in another row. A comma only splits when it is followed by
//! a space and the pieces trade places (a piece written alone in one row, or first in one
//! row and later in another), so `Kim, Alice` (family, given name), `Seoul, Korea` (one
//! place), `1,200` (a number) and sentences with commas stay one value. Both table routes
//! (`table_induce` without a schema, `record_table` with one) read lists here, and the
//! entity merge asks [`holds_part`] before it takes a name inside a list name as an alias.

use std::collections::HashMap;

use crate::schema::table_rows::{is_empty_mark, read_written};

/// Longest piece, in characters and words: longer is free text, not a name.
pub const MAX_PIECE_CHARS: usize = 60;
pub const MAX_PIECE_WORDS: usize = 6;
/// A list column with more distinct pieces than this is not split.
const MAX_DISTINCT_PIECES: usize = 1_000;

/// The mark between two values of one cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Separator {
    /// A line break inside the cell (Excel Alt+Enter).
    Newline,
    /// `;` or `；`.
    Semicolon,
    /// `|` or `｜`.
    Pipe,
    /// `、`.
    IdeographicComma,
    /// `／`.
    FullwidthSlash,
    /// `,` followed by a space.
    CommaSpace,
}

impl Separator {
    /// Tried in this order; the first one a column proves wins.
    pub const ALL: [Separator; 6] = [
        Separator::Newline,
        Separator::Semicolon,
        Separator::Pipe,
        Separator::IdeographicComma,
        Separator::FullwidthSlash,
        Separator::CommaSpace,
    ];

    /// The name logs and schemas use: `newline`, `semicolon`, `pipe`, ...
    pub fn name(self) -> &'static str {
        match self {
            Separator::Newline => "newline",
            Separator::Semicolon => "semicolon",
            Separator::Pipe => "pipe",
            Separator::IdeographicComma => "ideographic_comma",
            Separator::FullwidthSlash => "fullwidth_slash",
            Separator::CommaSpace => "comma",
        }
    }

    /// Reads a schema's `separator` value: the mark itself (`;`, `|`, `,`, `\n`, `、`,
    /// `／`) or its name (`semicolon`, `pipe`, `comma`, `newline`).
    pub fn parse(s: &str) -> Option<Separator> {
        let t = s.trim_matches(|c: char| c == ' ' || c == '\t');
        let by_mark = match t {
            ";" | "；" => Some(Separator::Semicolon),
            "|" | "｜" => Some(Separator::Pipe),
            "," | ", " => Some(Separator::CommaSpace),
            "\n" | "\r\n" | "\\n" => Some(Separator::Newline),
            "、" => Some(Separator::IdeographicComma),
            "／" => Some(Separator::FullwidthSlash),
            _ => None,
        };
        by_mark.or_else(|| {
            let l = t.to_ascii_lowercase().replace(['-', ' '], "_");
            Separator::ALL.into_iter().find(|s| {
                s.name() == l
                    || matches!(
                        (s, l.as_str()),
                        (Separator::Newline, "line_break" | "linebreak")
                    )
            })
        })
    }

    /// A strong separator never sits inside one name; a comma does (`Acme, Inc.`).
    fn strong(self) -> bool {
        self != Separator::CommaSpace
    }

    /// True when the separator is somewhere in `v`.
    fn within(self, v: &str) -> bool {
        v.char_indices().any(|(i, c)| self.at(v, i, c).is_some())
    }

    /// The byte length of the separator starting at `c` (at byte `i` of `v`), if one does.
    fn at(self, v: &str, i: usize, c: char) -> Option<usize> {
        let hit = match self {
            Separator::Newline => c == '\n' || c == '\r',
            Separator::Semicolon => c == ';' || c == '；',
            Separator::Pipe => c == '|' || c == '｜',
            Separator::IdeographicComma => c == '、',
            Separator::FullwidthSlash => c == '／',
            Separator::CommaSpace => {
                c == ','
                    && v[i + 1..]
                        .chars()
                        .next()
                        .is_some_and(|n| n == ' ' || n == '\u{a0}')
            }
        };
        hit.then(|| c.len_utf8())
    }
}

/// One value of a list cell: its text and its char range within the cell's value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece<'a> {
    pub text: &'a str,
    pub start: usize,
    pub end: usize,
}

/// The values of `cell` split at `sep`: trimmed, empty pieces dropped, a piece the cell
/// already holds (same text, case and spacing aside) dropped. One piece when `sep` is not
/// in the cell.
pub fn split(cell: &str, sep: Separator) -> Vec<Piece<'_>> {
    let mut bytes: Vec<(usize, usize)> = Vec::new();
    let mut from = 0usize;
    for (i, c) in cell.char_indices() {
        if i < from {
            continue;
        }
        if let Some(n) = sep.at(cell, i, c) {
            bytes.push((from, i));
            from = i + n;
        }
    }
    bytes.push((from, cell.len()));
    let mut out: Vec<Piece<'_>> = Vec::with_capacity(bytes.len());
    let mut seen: Vec<String> = Vec::with_capacity(bytes.len());
    for (s, e) in bytes {
        let raw = &cell[s..e];
        let text = raw.trim();
        if text.is_empty() {
            continue;
        }
        let key = fold(text);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let s = s + (raw.len() - raw.trim_start().len());
        let start = cell[..s].chars().count();
        out.push(Piece {
            text,
            start,
            end: start + text.chars().count(),
        });
    }
    out
}

/// Case, spacing and Unicode form do not tell two pieces apart.
fn fold(s: &str) -> String {
    crate::ir::nfc(s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn words(s: &str) -> usize {
    s.split_whitespace().count()
}

fn short(p: &str) -> bool {
    p.chars().count() <= MAX_PIECE_CHARS && words(p) <= MAX_PIECE_WORDS
}

/// Why a separator was not chosen for a column, for the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejected {
    /// Fewer than two cells hold the separator.
    Rare,
    /// A piece is longer than a name.
    Long,
    /// Every cell is `Family, Given` (two pieces, the second one word).
    NamePairs,
    /// A cell ends like a sentence.
    Sentence,
    /// No piece comes back in another row (as the comma needs it: alone, or first in one
    /// row and later in another).
    NoRecurrence,
    /// More distinct pieces than a dimension holds.
    TooMany,
}

/// How a column reads with one separator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verdict {
    /// Cells holding the separator.
    pub split_cells: usize,
    /// Non-empty cells.
    pub cells: usize,
    pub distinct_pieces: usize,
}

/// Judges one separator for the non-empty values of a column.
pub fn judge(values: &[&str], sep: Separator) -> Result<Verdict, Rejected> {
    // Per piece: rows holding it, and whether it stood alone, first or later in a cell.
    #[derive(Default)]
    struct Seen {
        rows: usize,
        alone: bool,
        first: bool,
        later: bool,
    }
    let mut seen: HashMap<String, Seen> = HashMap::new();
    let (mut split_cells, mut name_pairs) = (0usize, true);
    for v in values {
        let pieces = split(v, sep);
        let many = pieces.len() >= 2;
        if many {
            split_cells += 1;
        }
        name_pairs &= pieces.len() == 2 && words(pieces[1].text) == 1;
        if sep == Separator::CommaSpace
            && v.trim_end().ends_with(['.', '!', '?', '。', '！', '？'])
            && many
        {
            return Err(Rejected::Sentence);
        }
        for (k, p) in pieces.iter().enumerate() {
            if !short(p.text) {
                return Err(Rejected::Long);
            }
            let s = seen.entry(fold(p.text)).or_default();
            s.rows += 1;
            match (many, k) {
                (false, _) => s.alone = true,
                (true, 0) => s.first = true,
                (true, _) => s.later = true,
            }
        }
    }
    if split_cells < 2 {
        return Err(Rejected::Rare);
    }
    if sep == Separator::CommaSpace && name_pairs {
        return Err(Rejected::NamePairs);
    }
    let comes_back = seen
        .values()
        .any(|s| s.rows >= 2 && (sep.strong() || s.alone || (s.first && s.later)));
    if !comes_back {
        return Err(Rejected::NoRecurrence);
    }
    if seen.len() > MAX_DISTINCT_PIECES {
        return Err(Rejected::TooMany);
    }
    Ok(Verdict {
        split_cells,
        cells: values.len(),
        distinct_pieces: seen.len(),
    })
}

/// The separator a column of cells writes its lists with, or `None` when the column is
/// one value per cell. `column` names the column in the log (never a cell value).
pub fn column_separator<'a>(
    column: &str,
    values: impl Iterator<Item = &'a str>,
) -> Option<Separator> {
    let vals: Vec<&str> = values
        .map(str::trim)
        .filter(|v| !v.is_empty() && !is_empty_mark(v))
        .collect();
    if vals.len() < 2 {
        return None;
    }
    // A scan without copies first: most columns hold no separator at all.
    let candidates: Vec<(Separator, usize)> = Separator::ALL
        .into_iter()
        .filter_map(|sep| {
            let held = vals.iter().filter(|v| sep.within(v)).count();
            (held >= 2).then_some((sep, held))
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    // Numbers, however written (`1,200`, `$1,234.56`, `1.234,5`), are one value each.
    if vals
        .iter()
        .all(|v| read_written(v, false).is_some() || read_written(v, true).is_some())
    {
        return None;
    }
    for (sep, held) in candidates {
        match judge(&vals, sep) {
            Ok(v) => {
                tracing::debug!(
                    column,
                    separator = sep.name(),
                    split_cells = v.split_cells,
                    cells = v.cells,
                    distinct_pieces = v.distinct_pieces,
                    "list column: cells split into one value per piece"
                );
                return Some(sep);
            }
            Err(why) => {
                tracing::debug!(
                    column,
                    separator = sep.name(),
                    cells_with_separator = held,
                    cells = vals.len(),
                    reason = ?why,
                    "column kept one value per cell"
                );
            }
        }
    }
    None
}

/// Where each piece of `value` is written in `raw`, the cell's text as the source has it
/// (a quoted CSV cell writes `""` for `"`): char ranges within `raw`, found in order.
/// A piece not found verbatim is cited at the whole cell.
pub fn locate<'a>(value: &'a str, raw: &str, sep: Separator) -> Vec<(&'a str, usize, usize)> {
    let pieces = split(value, sep);
    if raw == value {
        return pieces
            .into_iter()
            .map(|p| (p.text, p.start, p.end))
            .collect();
    }
    let raw_len = raw.chars().count();
    let mut cursor_b = 0usize;
    pieces
        .into_iter()
        .map(|p| match raw[cursor_b..].find(p.text) {
            Some(at) => {
                let b = cursor_b + at;
                let start = raw[..b].chars().count();
                cursor_b = b + p.text.len();
                (p.text, start, start + p.text.chars().count())
            }
            None => (p.text, 0, raw_len),
        })
        .collect()
}

/// True when `name` reads as a list of several names: a strong separator between two
/// pieces, or a comma between pieces of two words or more (`Alice Kim, Bob Lee`; not
/// `Acme, Inc.` or `Kim, Alice`).
pub fn is_list_name(name: &str) -> bool {
    Separator::ALL.into_iter().any(|sep| {
        let pieces = split(name, sep);
        pieces.len() >= 2 && (sep.strong() || pieces.iter().all(|p| words(p.text) >= 2))
    })
}

/// True when `part` is one of the names the list name `whole` holds (`Bob Lee` in
/// `Alice Kim; Bob Lee`): such a name is another entity, never an alias of the list.
pub fn holds_part(whole: &str, part: &str) -> bool {
    let p = fold(part);
    Separator::ALL.into_iter().any(|sep| {
        let pieces = split(whole, sep);
        pieces.len() >= 2
            && (sep.strong() || pieces.iter().all(|q| words(q.text) >= 2))
            && pieces.iter().any(|q| fold(q.text) == p)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col(v: &[&str]) -> Option<Separator> {
        column_separator("c", v.iter().copied())
    }

    #[test]
    fn pieces_are_trimmed_deduplicated_and_located() {
        let p = split(" a ; b;; A ;c", Separator::Semicolon);
        let t: Vec<&str> = p.iter().map(|p| p.text).collect();
        assert_eq!(t, ["a", "b", "c"]);
        let s = " a ; b;; A ;c";
        for p in &p {
            let got: String = s.chars().skip(p.start).take(p.end - p.start).collect();
            assert_eq!(got, p.text);
        }
        assert_eq!(split("1,200", Separator::CommaSpace).len(), 1);
        assert_eq!(split("가、나", Separator::IdeographicComma).len(), 2);
    }

    #[test]
    fn list_columns_are_proven_by_their_values() {
        assert_eq!(
            col(&["Alice Kim, Bob Lee", "Bob Lee", "Carol Diaz, Alice Kim"]),
            Some(Separator::CommaSpace)
        );
        assert_eq!(
            col(&["Alice Kim; Bob Lee", "Bob Lee", "Carol Diaz; Alice Kim"]),
            Some(Separator::Semicolon)
        );
        assert_eq!(
            col(&["ontology|rust", "rust", "graph|ontology"]),
            Some(Separator::Pipe)
        );
        assert_eq!(col(&["a\nb", "b", "c\na"]), Some(Separator::Newline));
    }

    #[test]
    fn one_value_columns_are_not_split() {
        // Family, given name.
        assert_eq!(col(&["Kim, Alice", "Lee, Bob", "Kim, Carol"]), None);
        // Numbers.
        assert_eq!(col(&["1,200", "$1,234.56", "3,400"]), None);
        // One place each.
        assert_eq!(col(&["Seoul, Korea", "Busan, Korea", "Tokyo, Japan"]), None);
        // Sentences.
        assert_eq!(
            col(&[
                "A small tool, written in Rust.",
                "Fast, and safe.",
                "Reads tables, writes graphs."
            ]),
            None
        );
        // Only one cell holds the separator.
        let mut many: Vec<String> = (0..99).map(|i| format!("Author {i}")).collect();
        many.push("Author 1; Author 2".into());
        let refs: Vec<&str> = many.iter().map(String::as_str).collect();
        assert_eq!(col(&refs), None);
    }

    #[test]
    fn list_names_guard_merges() {
        assert!(holds_part("Alice Kim; Bob Lee", "Bob Lee"));
        assert!(holds_part("Alice Kim, Bob Lee", "bob lee"));
        assert!(!holds_part("Acme, Inc.", "Acme"));
        assert!(!holds_part("Kim, Alice", "Kim"));
        assert!(is_list_name("Alice Kim; Bob Lee"));
        assert!(!is_list_name("Acme, Inc."));
        assert!(!is_list_name("Bob Lee"));
    }

    #[test]
    fn separators_parse_from_schemas() {
        assert_eq!(Separator::parse(";"), Some(Separator::Semicolon));
        assert_eq!(Separator::parse("pipe"), Some(Separator::Pipe));
        assert_eq!(Separator::parse(","), Some(Separator::CommaSpace));
        assert_eq!(Separator::parse("newline"), Some(Separator::Newline));
        assert_eq!(Separator::parse("tab"), None);
    }
}
