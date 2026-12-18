//! Two table shapes read without a model, by fixed rules.
//!
//! A **header band**: the header is written over two or three rows, a group name over
//! its sub-columns (`지역 | 2023 | | 2024 |` above `| 매출 | 이익 | 매출 | 이익`). The rows
//! become one header (`2023 매출`, `2023 이익`), and the sub-header row is no record.
//!
//! A **group column**: a leading column whose value is written once at the top of its
//! group and left blank below (`영업부, 김철수` then `, 이영희`). Its blank cells take the
//! value above them. The rule is narrow so a table's chance blanks stay blank.

/// Most rows one header is written over.
pub const MAX_HEADER_ROWS: usize = 3;
/// Most leading columns read as group columns.
const MAX_GROUP_COLS: usize = 3;

/// The trimmed text of cell `c`, or `None` when blank or missing.
fn at<'a>(row: &[Option<&'a str>], c: usize) -> Option<&'a str> {
    row.get(c)
        .copied()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// True for a number as tables write one: `1,234`, `-5.5`, `12%`, `$3`, `(20)`.
pub fn is_number(v: &str) -> bool {
    let t: String = v
        .chars()
        .filter(|c| !matches!(c, ',' | '%' | '$' | '€' | '£' | '¥' | '₩' | '(' | ')' | ' '))
        .collect();
    !t.is_empty() && t.parse::<f64>().is_ok()
}

/// True when `lower` is a sub-header row of `upper`, with `below` the rows under it:
/// at least two names and no number; the leftmost cell spans both rows (blank or
/// repeated below, or a blank top-left corner); an upper cell over two or more columns
/// (blank or repeated to its right) whose lower cells differ; and a number under one of
/// the sub-header names, as data sits under a sub-header (a first data row of text
/// under duplicate headers is no sub-header).
fn is_band(upper: &[Option<&str>], lower: &[Option<&str>], below: &[Vec<Option<&str>>]) -> bool {
    let width = upper.len().max(lower.len());
    let names: Vec<&str> = (0..width).filter_map(|c| at(lower, c)).collect();
    if names.len() < 2 || names.iter().any(|v| is_number(v)) {
        return false;
    }
    let spans = at(upper, 0).is_none() || at(lower, 0).is_none() || at(lower, 0) == at(upper, 0);
    let group = (1..width).any(|c| {
        let (up, left) = (at(upper, c), at(upper, c - 1));
        left.is_some()
            && (up.is_none() || up == left)
            && at(lower, c).is_some()
            && at(lower, c - 1).is_some()
            && at(lower, c) != at(lower, c - 1)
    });
    let data = (0..width)
        .any(|c| at(lower, c).is_some() && below.iter().any(|r| at(r, c).is_some_and(is_number)));
    spans && group && data
}

/// The value of cell `c` of header row `r` as its column reads it: written, or, in an
/// upper row of the band, the group name written to its left over a run of blanks that
/// have names below them.
fn band_cell<'a>(rows: &[Vec<Option<&'a str>>], r: usize, c: usize) -> Option<&'a str> {
    if let Some(v) = at(&rows[r], c) {
        return Some(v);
    }
    let named_below = |k: usize| rows[r + 1..].iter().any(|row| at(row, k).is_some());
    if r + 1 == rows.len() || !named_below(c) {
        return None;
    }
    for k in (0..c).rev() {
        if let Some(v) = at(&rows[r], k) {
            return Some(v);
        }
        if !named_below(k) {
            return None;
        }
    }
    None
}

/// The header of a table whose first rows are `rows` (the header row, then up to
/// [`MAX_HEADER_ROWS`] rows below it): one name per column (`None` for a blank one), and
/// how many of the rows it was written over (1 when there is no band). A band's names
/// are its rows' names top-down, a name repeated from the row above written once:
/// `2023 매출`, `지역`.
pub fn header_band(rows: &[Vec<Option<&str>>]) -> (Vec<Option<String>>, usize) {
    let Some(first) = rows.first() else {
        return (Vec::new(), 0);
    };
    let mut used = 1usize;
    while used < MAX_HEADER_ROWS
        && used + 1 < rows.len()
        && is_band(&rows[used - 1], &rows[used], &rows[used + 1..])
    {
        used += 1;
    }
    if used == 1 {
        return (first.iter().map(|c| c.map(str::to_string)).collect(), 1);
    }
    let band = &rows[..used];
    let width = band.iter().map(Vec::len).max().unwrap_or(0);
    let names = (0..width)
        .map(|c| {
            let mut parts: Vec<&str> = Vec::with_capacity(used);
            for r in 0..used {
                if let Some(v) = band_cell(band, r, c) {
                    if parts.last() != Some(&v) {
                        parts.push(v);
                    }
                }
            }
            (!parts.is_empty()).then(|| parts.join(" "))
        })
        .collect();
    tracing::debug!(
        rows = used,
        columns = width,
        "header band merged into one header"
    );
    (names, used)
}

/// The leading columns of a table's data `rows` that are group columns: the first row
/// holds a value, no value is a number, blank cells are at least as many as values (a
/// group spans two rows on average), and every row blank there holds values in at
/// least half the columns to its right. A column right of a group column may be one
/// too (`대분류`, `중분류`).
pub fn group_columns(rows: &[Vec<Option<&str>>], width: usize) -> Vec<usize> {
    let mut cols = Vec::new();
    if rows.len() < 2 {
        return cols;
    }
    for c in 0..MAX_GROUP_COLS.min(width.saturating_sub(1)) {
        if at(&rows[0], c).is_none() {
            break;
        }
        let right = width - c - 1;
        let mut blanks = 0usize;
        let mut values = 0usize;
        let mut ok = true;
        for row in rows {
            match at(row, c) {
                Some(v) if is_number(v) => {
                    ok = false;
                    break;
                }
                Some(_) => values += 1,
                None => {
                    blanks += 1;
                    let filled = (c + 1..width).filter(|&k| at(row, k).is_some()).count();
                    if filled == 0 || filled * 2 < right {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !ok || blanks == 0 || blanks < values {
            break;
        }
        cols.push(c);
    }
    if !cols.is_empty() {
        tracing::debug!(columns = ?cols, rows = rows.len(), "group columns found");
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows<'a>(t: &[&'a str]) -> Vec<Vec<Option<&'a str>>> {
        t.iter()
            .map(|l| l.split(',').map(|c| (!c.is_empty()).then_some(c)).collect())
            .collect()
    }

    fn names(r: &[&str]) -> (Vec<String>, usize) {
        let (n, used) = header_band(&rows(r));
        (n.into_iter().map(Option::unwrap_or_default).collect(), used)
    }

    #[test]
    fn two_row_headers_merge_and_plain_ones_stay() {
        let want = ["지역", "2023 매출", "2023 이익", "2024 매출", "2024 이익"];
        // Blank cells (CSV) and repeated ones (merged cells expanded) read the same.
        assert_eq!(
            names(&[
                "지역,2023,,2024,",
                ",매출,이익,매출,이익",
                "서울,100,10,120,12"
            ]),
            (want.map(String::from).to_vec(), 2)
        );
        assert_eq!(
            names(&[
                "지역,2023,2023,2024,2024",
                "지역,매출,이익,매출,이익",
                "서울,100,10,120,12"
            ]),
            (want.map(String::from).to_vec(), 2)
        );
        // A blank top-left corner over the row label.
        assert_eq!(
            names(&[",2023,", "지역,매출,이익", "서울,1,2"]).0,
            ["지역", "2023 매출", "2023 이익"]
        );
        // A data row is never a sub-header: it holds numbers, or no cell spans both rows.
        assert_eq!(names(&["지역,매출,이익", "서울,100,10"]).1, 1);
        assert_eq!(names(&["name,city,", "Kim,Seoul,x"]).1, 1);
        assert_eq!(names(&["부서,이름,직급", "영업부,김철수,과장"]).1, 1);
        assert_eq!(names(&["name,phone,phone", "Kim,,010-1234"]).1, 1);
        // Duplicate headers over a first data row of text.
        assert_eq!(
            names(&[
                "name,team,team,,note",
                "Alex,Core,Ops,x1,",
                "Naru,Core,Ops,x2,"
            ])
            .1,
            1
        );
        assert_eq!(
            names(&["name,team,team", ",Core,Ops", "Naru,Core,Ops"]).1,
            1
        );
        // No row under the band: nothing tells a sub-header from a record.
        assert_eq!(names(&["지역,2023,,2024,", ",매출,이익,매출,이익"]).1, 1);
        assert!(is_number("(1,200)") && is_number("12%") && !is_number("Q1"));
    }

    #[test]
    fn group_columns_are_narrow() {
        let r = rows(&["영업부,김철수,과장", ",이영희,대리", ",박민수,사원"]);
        assert_eq!(group_columns(&r, 3), [0]);
        let r = rows(&[
            "A,x,i1,1", ",,i2,2", ",y,i3,3", "B,z,i4,4", ",,i5,5", ",,i6,6",
        ]);
        assert_eq!(group_columns(&r, 4), [0, 1]);
        // Chance blanks: fewer blanks than values, a blank first row, numbers, a blank
        // row with too little to its right.
        assert!(group_columns(&rows(&["Kim,Seoul,30", "Lee,,40", ",Busan,50"]), 3).is_empty());
        assert!(group_columns(&rows(&[",Seoul,30", "Lee,Busan,40", ",Daegu,50"]), 3).is_empty());
        assert!(group_columns(&rows(&["1,Kim,30", ",Lee,40", ",Park,50"]), 3).is_empty());
        assert!(group_columns(&rows(&["A,x,1,2", ",,,3", ",,,4"]), 4).is_empty());
    }
}
