//! Jupyter notebooks (`.ipynb`): code cells go through the source code reader as one
//! program (a function defined in cell 2 and called in cell 5 is linked), each fact
//! citing its cell and the line in that cell; Markdown cells come back as prose.

use serde_json::Value;
use tracing::info;

use crate::graph::Graph;
use crate::structured::{Extracted, Lang};
use crate::{Locator, Role, Segment};

pub(crate) fn sniff(head: &str) -> bool {
    let probe = crate::structured::head_probe(head, 8192);
    head.starts_with('{') && probe.contains("\"cells\"") && head.contains("\"nbformat\"")
}

fn source(cell: &Value) -> String {
    match cell.get("source") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
        _ => String::new(),
    }
}

pub(crate) fn convert(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let v: Value = serde_json::from_str(text).map_err(|e| crate::malformed("ipynb", e))?;
    let cells = v
        .get("cells")
        .and_then(Value::as_array)
        .ok_or_else(|| crate::malformed("ipynb", "no cells array"))?;
    let lang = v
        .pointer("/metadata/language_info/name")
        .or_else(|| v.pointer("/metadata/kernelspec/language"))
        .and_then(Value::as_str)
        .and_then(Lang::from_name)
        .unwrap_or(Lang::Python);

    let mut program = String::new();
    // Line of `program` (index) -> (cell, line in cell), both 1-based.
    let mut map: Vec<(u32, u32)> = Vec::new();
    let mut prose = Vec::new();
    let mut title = None;
    let mut code_cells = 0usize;
    for (i, cell) in cells.iter().enumerate() {
        let n = i as u32 + 1;
        let src = source(cell);
        match cell.get("cell_type").and_then(Value::as_str) {
            Some("code") => {
                code_cells += 1;
                for (k, line) in src.lines().enumerate() {
                    let t = line.trim_start();
                    // IPython magics and shell escapes are not code.
                    if t.starts_with('%') || t.starts_with('!') {
                        program.push('\n');
                    } else {
                        program.push_str(line);
                        program.push('\n');
                    }
                    map.push((n, k as u32 + 1));
                }
            }
            Some("markdown") if !src.trim().is_empty() => {
                if title.is_none() {
                    title = src
                        .lines()
                        .find_map(|l| l.strip_prefix("# "))
                        .map(|t| t.trim().to_string());
                }
                prose.push(Segment::text(
                    Role::Body,
                    Locator {
                        cell: Some(n),
                        ..Locator::default()
                    },
                    src.trim(),
                ));
            }
            _ => {}
        }
    }
    let mut g = Graph::default();
    if code_cells > 0 && !program.trim().is_empty() {
        crate::code::parse_into(&mut g, &program, lang, file, &|l| {
            let (cell, line) = map.get(l as usize - 1).copied().unwrap_or((0, l));
            Locator {
                cell: (cell > 0).then_some(cell),
                line: Some(line),
                ..Locator::default()
            }
        });
    }
    info!(
        cells = cells.len(),
        code_cells,
        markdown_cells = prose.len(),
        language = lang.name(),
        "notebook read"
    );
    Ok(Extracted {
        graph: g,
        prose,
        title,
    })
}
