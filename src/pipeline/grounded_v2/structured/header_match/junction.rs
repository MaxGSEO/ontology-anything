//! Key columns and junction tables.
//!
//! * **A key column names its type.** A header that is the one declared key of exactly one
//!   entity type (its name, an alias, or either behind the type's name: `sku`,
//!   `student_id` for a `Student` keyed by `id`) holds references to that type. A key
//!   several types share (`id`, `code`) names none of them, and neither does `name`, which
//!   names the row.
//! * **A junction table** has no entity type of its own: its key columns name the entities
//!   a relation joins, and each row is one relation (`student_id, course_id, grade`).
//! * **Nothing is guessed.** With several relations between the two types, the table's
//!   name or a column only one of them declares picks one; a relation within one type
//!   (`follower_id, followee_id`) needs a column that says which end it is: one of the
//!   relation's `aliases`, or values that repeat the key column's. Otherwise the plan
//!   lists the candidates and no relation is made.

use std::collections::HashSet;

use super::{
    canon, column_values, exact_prop, fold, mostly_in, relation_prop_columns, strip_name_id_suffix,
    strip_unit, token_props, tokens, type_names, Cell, EntityTypeDef, HeaderRole, OntologySchema,
};
use crate::schema::RelationTypeDef;

/// How a table whose rows are relations maps to the schema. Its end columns are
/// [`HeaderRole::Entity`] in the plan.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Junction {
    /// The columns that name entities, each with its type.
    pub ends: Vec<(usize, String)>,
    /// Columns that describe an end's entity (`student_name` beside `student_id`).
    pub described: Vec<(usize, HeaderRole)>,
    /// Each relation a row states: its type, source column and target column.
    pub links: Vec<(String, usize, usize)>,
    /// End columns a relation joins, but which relation or which way is not known.
    pub undecided: Vec<Undecided>,
}

/// Columns that several relations, or one relation both ways, could join.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Undecided {
    /// The two columns (the row entity's own column is `None`).
    pub columns: (Option<usize>, usize),
    /// The two types.
    pub types: (String, String),
    /// The relations that fit, sorted. Empty when no relation joins the types.
    pub relations: Vec<String>,
}

impl Undecided {
    /// The `meta.warnings` line for the `rows` rows of `table` that name both ends. Column
    /// and type names only, never a cell.
    pub fn warning(&self, table: &str, headers: &[String], rows: usize) -> String {
        let (a, b) = &self.types;
        let s = if rows == 1 { "" } else { "s" };
        let names = super::and_list(&self.relations);
        if self.relations.is_empty() {
            return format!(
                "table \"{table}\": {rows} row{s} name a {a} and a {b}, but no relation joins the two types, so no relation was made"
            );
        }
        if a == b {
            let head = |c: usize| headers.get(c).map_or("", |h| h.trim());
            let cols = match self.columns.0 {
                Some(c) => format!("\"{}\" and \"{}\"", head(c), head(self.columns.1)),
                None => format!("\"{}\"", head(self.columns.1)),
            };
            return format!(
                "table \"{table}\": {rows} row{s} may state {names} between two {a} entities, but no header says which of {cols} is the target, so no relation was made (list the target's column in the relation's aliases)"
            );
        }
        format!(
            "table \"{table}\": {rows} row{s} join {a} and {b}, but {names} {} fit, so no relation was made",
            if self.relations.len() == 2 { "both" } else { "all" }
        )
    }
}

/// The one key that identifies an entity of `et` by itself. A key inherited from a parent
/// type is the parent's.
pub fn single_key<'a>(schema: &OntologySchema, et: &'a EntityTypeDef) -> Option<&'a str> {
    let inherited = |k: &String| {
        schema
            .entity_types
            .iter()
            .any(|p| p.name != et.name && p.keys.contains(k) && schema.is_a(&et.name, &p.name))
    };
    let mut own = et.keys.iter().filter(|k| !inherited(k));
    match (own.next(), own.next()) {
        (Some(k), None) => Some(k),
        _ => None,
    }
}

/// The types whose single key header `h` names. A type keyed by its name has no key column:
/// its name columns are read by the header rules.
pub fn key_types<'a>(schema: &'a OntologySchema, h: &str) -> Vec<&'a EntityTypeDef> {
    let (f, full) = (fold(strip_unit(h)), fold(h));
    if f.is_empty() && full.is_empty() {
        return Vec::new();
    }
    schema
        .entity_types
        .iter()
        .filter(|et| {
            let Some(k) = single_key(schema, et).filter(|k| canon(&fold(k)) != "name") else {
                return false;
            };
            let aliases = et.properties.get(k).map_or(&[][..], |d| &d.aliases);
            let names = type_names(et);
            std::iter::once(fold(k))
                .chain(aliases.iter().map(|a| fold(a)))
                .filter(|k| !k.is_empty())
                .any(|k| {
                    [&f, &full].iter().any(|h| {
                        **h == k || names.iter().any(|n| h.strip_prefix(n.as_str()) == Some(&k))
                    })
                })
        })
        .collect()
}

/// The one type whose key header `h` names.
pub fn key_type<'a>(schema: &'a OntologySchema, h: &str) -> Option<&'a EntityTypeDef> {
    match key_types(schema, h).as_slice() {
        [et] => Some(et),
        _ => None,
    }
}

/// The type header `h` names outright: `student`, `student_name`, `student_id`,
/// `student_title`.
pub fn named_type<'a>(schema: &'a OntologySchema, h: &str) -> Option<&'a EntityTypeDef> {
    let f = fold(strip_unit(h));
    schema.entity_types.iter().find(|et| {
        type_names(et).iter().any(|n| {
            f.strip_prefix(n.as_str())
                .is_some_and(|r| matches!(r, "" | "name" | "id" | "title"))
        })
    })
}

/// The binary relations that can join an entity of type `a` to one of type `b`, each with
/// `true` when `a` is its source. Subtypes fit where their parent does; a relation that
/// fits both ways is listed twice.
pub fn joining(schema: &OntologySchema, a: &str, b: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for r in schema.relation_types.iter().filter(|r| !r.is_nary()) {
        if schema.relation_endpoints_match(&r.name, a, b) {
            out.push((r.name.clone(), true));
        }
        if schema.relation_endpoints_match(&r.name, b, a) {
            out.push((r.name.clone(), false));
        }
    }
    out
}

/// Words of a relation's name that say nothing of what it states.
const SMALL_WORDS: &[&str] = &[
    "in", "to", "of", "for", "by", "with", "on", "at", "as", "has", "have", "is", "was", "from",
    "and", "the", "a", "an",
];

/// A word without its endings, so a table and a relation named after one verb agree:
/// `enrollments`, `enrolled` and `enrolment` are `enrol`; `assignments` and `assigned` are
/// `assign`; `follower` and `followee` are `follow`.
fn root(word: &str) -> String {
    const ENDINGS: &[&str] = &[
        "ments", "ment", "ations", "ation", "ships", "ship", "ings", "ing", "ees", "ee", "ers",
        "er", "ors", "or", "als", "al", "ed", "es", "s", "e",
    ];
    let mut w = word.to_lowercase();
    while let Some(cut) = ENDINGS.iter().find_map(|s| {
        w.strip_suffix(s)
            .filter(|r| r.chars().count() >= 4)
            .map(str::len)
    }) {
        w.truncate(cut);
    }
    let mut last = w.chars().rev();
    if let (Some(a), Some(b)) = (last.next(), last.next()) {
        if a == b && w.chars().count() > 4 {
            w.pop();
        }
    }
    w
}

/// The roots of a name's telling words.
fn roots(name: &str) -> HashSet<String> {
    tokens(name)
        .iter()
        .filter(|w| !SMALL_WORDS.contains(&w.as_str()))
        .map(|w| root(w))
        .filter(|r| r.chars().count() >= 3)
        .collect()
}

/// The relation among `cands` that the table's name, or a column, points at. Columns point
/// at a relation when it declares every column any candidate does, and no other does. When
/// the name and the columns disagree, neither counts.
fn choose(
    schema: &OntologySchema,
    cands: &[(String, bool)],
    title: Option<&str>,
    headers: &[String],
    ends: &[usize],
    types: (&str, &str),
) -> Option<usize> {
    let type_roots: HashSet<String> = schema
        .entity_types
        .iter()
        .filter(|t| t.name == types.0 || t.name == types.1)
        .flat_map(|t| std::iter::once(&t.name).chain(&t.synonyms))
        .flat_map(|n| roots(n))
        .collect();
    let table = title.map(roots).unwrap_or_default();
    let by_name: Vec<usize> = (0..cands.len())
        .filter(|&i| {
            let rel = schema
                .relation_types
                .iter()
                .find(|r| r.name == cands[i].0)
                .expect("a candidate is a schema relation");
            std::iter::once(&rel.name).chain(&rel.aliases).any(|n| {
                let named = roots(n);
                named
                    .iter()
                    .any(|r| !type_roots.contains(r) && table.contains(r))
                    || headers
                        .iter()
                        .enumerate()
                        .any(|(c, h)| !ends.contains(&c) && fold(h) == fold(n))
            })
        })
        .collect();
    let declared: Vec<HashSet<usize>> = cands
        .iter()
        .map(|(r, _)| {
            relation_prop_columns(schema, r, headers, ends)
                .into_iter()
                .map(|(_, c)| c)
                .collect()
        })
        .collect();
    let by_columns: Vec<usize> = (0..cands.len())
        .filter(|&i| {
            (0..cands.len()).all(|j| {
                i == j || (declared[j].is_subset(&declared[i]) && declared[j] != declared[i])
            })
        })
        .collect();
    let picked = match (by_name.as_slice(), by_columns.as_slice()) {
        ([a], [b]) if a == b => Some(*a),
        ([a], []) => Some(*a),
        ([], [b]) => Some(*b),
        _ => None,
    };
    if let Some(i) = picked {
        tracing::info!(
            relation = %cands[i].0,
            candidates = cands.len(),
            by_table_name = !by_name.is_empty(),
            by_columns = !by_columns.is_empty(),
            "one of several relations picked for a junction table"
        );
    }
    picked
}

/// True when header `h` names who does what relation `r` states (`follower` of `FOLLOWS`,
/// `manager` of `MANAGES`), so it is the source. In `OWNED_BY` the `owner` is the target.
fn is_agent(r: &RelationTypeDef, h: &str) -> bool {
    let name = tokens(&r.name);
    let f = fold(strip_unit(h));
    let base = strip_name_id_suffix(&f);
    !name.iter().any(|w| w == "by")
        && (base.ends_with("er") || base.ends_with("or"))
        && name.first().is_some_and(|w| root(w) == root(base))
}

fn names_alias(r: &RelationTypeDef, h: &str) -> bool {
    let f = fold(strip_unit(h));
    let base = strip_name_id_suffix(&f);
    r.aliases.iter().any(|a| {
        let a = fold(a);
        !a.is_empty() && (a == f || a == base)
    })
}

fn looks_like_reference(h: &str) -> bool {
    tokens(h)
        .last()
        .is_some_and(|w| matches!(w.as_str(), "id" | "ref" | "key" | "no" | "code"))
}

/// A table of pairs within one type. `known` are the columns that hold its key.
fn within_one_type(
    schema: &OntologySchema,
    headers: &[String],
    rows: &[Vec<Option<Cell>>],
    ty: Option<&EntityTypeDef>,
    known: &[usize],
) -> Option<Junction> {
    let mut decided: Vec<(String, String, usize, usize)> = Vec::new();
    let mut open: Vec<(String, String, Vec<usize>)> = Vec::new();
    for r in schema.relation_types.iter().filter(|r| !r.is_nary()) {
        let of = match ty {
            Some(t) if schema.relation_endpoints_match(&r.name, &t.name, &t.name) => t,
            None if r.source == r.target => {
                match schema.entity_types.iter().find(|t| t.name == r.source) {
                    Some(t) if single_key(schema, t).is_some() => t,
                    _ => continue,
                }
            }
            _ => continue,
        };
        let props: Vec<usize> = relation_prop_columns(schema, &r.name, headers, known)
            .into_iter()
            .map(|(_, c)| c)
            .collect();
        let free: Vec<usize> = (0..headers.len()).filter(|c| !props.contains(c)).collect();
        let aliased: Vec<usize> = free
            .iter()
            .copied()
            .filter(|&c| names_alias(r, &headers[c]))
            .collect();
        let verb = tokens(&r.name).first().map(|w| root(w)).unwrap_or_default();
        let akin: Vec<usize> = free
            .iter()
            .copied()
            .filter(|&c| {
                let first = tokens(&headers[c]).first().map(|w| root(w));
                first.as_deref() == Some(verb.as_str())
            })
            .collect();
        // The columns that hold entities of the type, as far as the headers tell.
        let mut cols: Vec<usize> = known.to_vec();
        for c in aliased.iter().chain(&akin) {
            if !cols.contains(c) {
                cols.push(*c);
            }
        }
        let push = |decided: &mut Vec<_>, x: usize, other: usize, x_is_source: bool| {
            let (s, t) = if x_is_source { (x, other) } else { (other, x) };
            decided.push((r.name.clone(), of.name.clone(), s, t));
        };
        if let [x] = aliased.as_slice() {
            let only = |v: Vec<usize>| match v.as_slice() {
                [c] => Some(*c),
                _ => None,
            };
            let rest = |v: &[usize]| v.iter().copied().filter(|c| c != x).collect::<Vec<_>>();
            let other = only(rest(known)).or_else(|| only(rest(&akin))).or_else(|| {
                only(
                    rest(&free)
                        .into_iter()
                        .filter(|&c| looks_like_reference(&headers[c]))
                        .collect(),
                )
            });
            if let Some(o) = other {
                push(&mut decided, *x, o, is_agent(r, &headers[*x]));
                continue;
            }
        }
        if let ([k], true) = (known, aliased.is_empty()) {
            let names: HashSet<String> = column_values(rows, *k).into_iter().collect();
            let same: Vec<usize> = free
                .iter()
                .copied()
                .filter(|c| c != k && mostly_in(&column_values(rows, *c), &names))
                .collect();
            if let [x] = same.as_slice() {
                if is_agent(r, &headers[*x]) {
                    open.push((r.name.clone(), of.name.clone(), vec![*k, *x]));
                } else {
                    push(&mut decided, *x, *k, false);
                }
                continue;
            }
        }
        if cols.len() >= 2 {
            cols.sort_unstable();
            open.push((r.name.clone(), of.name.clone(), cols));
        }
    }
    if let ([(rel, ty, s, t)], []) = (decided.as_slice(), open.as_slice()) {
        return Some(Junction {
            ends: vec![(*s, ty.clone()), (*t, ty.clone())],
            links: vec![(rel.clone(), *s, *t)],
            ..Default::default()
        });
    }
    open.extend(
        decided
            .into_iter()
            .map(|(rel, ty, s, t)| (rel, ty, vec![s.min(t), s.max(t)])),
    );
    let (_, ty, cols) = open.first()?.clone();
    let (a, b) = (*cols.first()?, *cols.get(1)?);
    let mut relations: Vec<String> = open
        .into_iter()
        .filter(|(_, t, c)| *t == ty && c.contains(&a) && c.contains(&b))
        .map(|(r, _, _)| r)
        .collect();
    relations.sort();
    relations.dedup();
    Some(Junction {
        ends: vec![(a, ty.clone()), (b, ty.clone())],
        undecided: vec![Undecided {
            columns: (Some(a), b),
            types: (ty.clone(), ty),
            relations,
        }],
        ..Default::default()
    })
}

/// Reads the headers as a junction table: `None` when no column holds a type's key. `given`
/// are columns whose type is known otherwise (a database's foreign keys).
pub fn detect(
    schema: &OntologySchema,
    headers: &[String],
    rows: &[Vec<Option<Cell>>],
    title: Option<&str>,
    given: &[(usize, String)],
) -> Option<Junction> {
    let given_type = |i: usize| {
        let (_, ty) = given.iter().find(|(c, _)| *c == i)?;
        schema.entity_types.iter().find(|t| t.name == *ty)
    };
    let mut ends: Vec<(usize, &EntityTypeDef)> = headers
        .iter()
        .enumerate()
        .filter_map(|(i, h)| Some((i, given_type(i).or_else(|| key_type(schema, h))?)))
        .collect();
    if ends.is_empty() {
        return within_one_type(schema, headers, rows, None, &[]);
    }
    // `student` or `student_name`: the name of the student its key column gives, or, with
    // no key column, the student.
    let mut described: Vec<(usize, HeaderRole)> = Vec::new();
    for (i, h) in headers.iter().enumerate() {
        if ends.iter().any(|(c, _)| *c == i) || !key_types(schema, h).is_empty() {
            continue;
        }
        let Some(et) = named_type(schema, h) else {
            continue;
        };
        if ends.iter().any(|(_, t)| t.name == et.name) {
            let p = exact_prop(et, h).unwrap_or_else(|| "name".into());
            described.push((i, HeaderRole::Prop(et.name.clone(), p)));
        } else {
            ends.push((i, et));
        }
    }
    ends.sort_by_key(|(c, _)| *c);
    let mut types: Vec<&EntityTypeDef> = Vec::new();
    for (_, t) in &ends {
        if !types.iter().any(|x| x.name == t.name) {
            types.push(t);
        }
    }
    if let [ty] = types.as_slice() {
        let known: Vec<usize> = ends.iter().map(|(c, _)| *c).collect();
        if let Some(j) = within_one_type(schema, headers, rows, Some(ty), &known) {
            return Some(Junction { described, ..j });
        }
    }
    let cols: Vec<usize> = ends.iter().map(|(c, _)| *c).collect();
    let mut out = Junction {
        ends: ends.iter().map(|(c, t)| (*c, t.name.clone())).collect(),
        described,
        ..Default::default()
    };
    let mut unjoined: Vec<Undecided> = Vec::new();
    let declared = |ty: &str| schema.entity_types.iter().position(|t| t.name == ty);
    for (x, (a, ta)) in ends.iter().enumerate() {
        for (b, tb) in &ends[x + 1..] {
            if ta.name == tb.name {
                continue;
            }
            let cands = joining(schema, &ta.name, &tb.name);
            let mut open = Undecided {
                columns: (Some(*a), *b),
                // In the schema's order: a database's columns come in none.
                types: if declared(&ta.name) <= declared(&tb.name) {
                    (ta.name.clone(), tb.name.clone())
                } else {
                    (tb.name.clone(), ta.name.clone())
                },
                relations: cands.iter().map(|(r, _)| r.clone()).collect(),
            };
            open.relations.sort();
            open.relations.dedup();
            // Two columns of one type: which of them a relation to a third means is open.
            let one_each = [ta, tb]
                .iter()
                .all(|t| ends.iter().filter(|(_, o)| o.name == t.name).count() == 1);
            let pick = match cands.len() {
                0 => {
                    unjoined.push(open);
                    continue;
                }
                1 if one_each => Some(0),
                _ if one_each => {
                    choose(schema, &cands, title, headers, &cols, (&ta.name, &tb.name))
                }
                _ => None,
            };
            match pick {
                Some(i) => {
                    let (rel, a_is_source) = cands[i].clone();
                    let (s, t) = if a_is_source { (*a, *b) } else { (*b, *a) };
                    out.links.push((rel, s, t));
                }
                None => out.undecided.push(open),
            }
        }
    }
    if out.links.is_empty() && out.undecided.is_empty() {
        out.undecided = unjoined;
    }
    Some(out)
}

/// The junction a table is when `row`, the type its headers describe, is not what a row
/// is: every column `row` would take besides its key is also a property of the one
/// relation that joins it to the other key column, and its key repeats in the rows
/// (`user_id, project_id, role` with a `role` on both User and ASSIGNED_TO).
pub(super) fn instead_of_row(
    schema: &OntologySchema,
    row: &EntityTypeDef,
    headers: &[String],
    rows: &[Vec<Option<Cell>>],
    title: Option<&str>,
) -> Option<Junction> {
    const SAMPLE: usize = 1_000;
    let key = headers
        .iter()
        .position(|h| key_type(schema, h).is_some_and(|t| t.name == row.name))?;
    let j = detect(schema, headers, rows, title, &[])?;
    let [(rel, s, t)] = j.links.as_slice() else {
        return None;
    };
    if !j.undecided.is_empty() || j.ends.len() != 2 || !(*s == key || *t == key) {
        return None;
    }
    let ends = [*s, *t];
    let stated: Vec<usize> = relation_prop_columns(schema, rel, headers, &ends)
        .into_iter()
        .map(|(_, c)| c)
        .collect();
    let own = type_names(row);
    let others = super::other_names(schema, Some(&row.name));
    let all_stated = headers.iter().enumerate().all(|(c, h)| {
        ends.contains(&c)
            || stated.contains(&c)
            || (exact_prop(row, h).is_none() && token_props(row, h, &own, &others).is_empty())
    });
    let mut seen: HashSet<&str> = HashSet::new();
    let repeats = rows
        .iter()
        .take(SAMPLE)
        .filter_map(|r| r.get(key)?.as_ref())
        .map(|c| c.value.trim())
        .filter(|v| !v.is_empty())
        .any(|v| !seen.insert(v));
    if !(all_stated && repeats) {
        return None;
    }
    tracing::info!(
        entity_type = %row.name,
        relation = %rel,
        "key repeats across rows and the relation declares the other columns; read as a junction table"
    );
    Some(j)
}

#[cfg(test)]
mod tests {
    use super::root;

    #[test]
    fn a_table_and_a_relation_named_after_one_verb_share_a_root() {
        for (a, b) in [
            ("enrollments", "enrolled"),
            ("enrolments", "enrolled"),
            ("assignments", "assigned"),
            ("memberships", "member"),
            ("follower", "follows"),
            ("followee", "follows"),
            ("waitlist", "waitlisted"),
            ("purchases", "purchased"),
        ] {
            assert_eq!(root(a), root(b), "{a} / {b}");
        }
        assert_ne!(root("orders"), root("ordinary"));
        assert_ne!(root("manager"), root("mentor"));
    }
}
