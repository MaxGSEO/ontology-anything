//! Values of one fact that disagree: the comparison every merge uses, the `conflict`
//! hold that keeps the dropped value with its quote, and the property fold that
//! [`super::merge_parts`] applies across the parts of an input.

use super::{HeldFact, HeldReason, Provenance};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

/// True when `a` and `b` state the same value: equal JSON, a number and its text
/// (`100000` and `"100000"`), or text equal after NFC, spacing and case folding.
pub fn same_value(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    let num = |v: &Value| match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    if a.is_number() || b.is_number() {
        if let (Some(x), Some(y)) = (num(a), num(b)) {
            return (x - y).abs() < 1e-9;
        }
    }
    let text = |v: &Value| {
        super::identity::normalize(&v.as_str().map_or_else(|| v.to_string(), str::to_string))
    };
    text(a) == text(b)
}

/// Where a provenance was stated, for a `*_file` field: the file, else the place in a
/// document (`Sales!A1:D20`, `page 3`).
fn place(p: &Option<Provenance>) -> Option<String> {
    let doc = &p.as_ref()?.doc;
    doc.file
        .clone()
        .or_else(|| (!doc.is_empty()).then(|| doc.describe()))
}

/// A `property` fact held with reason `conflict`: `dropped` lost to `kept` for
/// `property` of fact `fact_type` (`Person.title`) named `name`. `detail` has both values
/// with their quotes and, when the provenance names one, the file each was stated in
/// (`kept_file`, `dropped_file`). The hold carries the
/// dropped value's provenance.
pub fn conflict_hold(
    fact_type: String,
    name: String,
    property: &str,
    kept: (Value, Option<Provenance>),
    dropped: (Value, Option<Provenance>),
) -> HeldFact {
    let quote = |p: &Option<Provenance>| p.as_ref().and_then(|p| p.evidence.clone());
    let mut detail = json!({
        "property": property,
        "kept": kept.0,
        "kept_evidence": quote(&kept.1),
        "dropped": dropped.0,
        "dropped_evidence": quote(&dropped.1),
    });
    let file = |p: &Option<Provenance>| p.as_ref().and_then(|p| p.doc.file.clone());
    if let Some(o) = detail.as_object_mut() {
        if let Some(f) = file(&kept.1) {
            o.insert("kept_file".into(), json!(f));
        }
        if let Some(f) = file(&dropped.1) {
            o.insert("dropped_file".into(), json!(f));
        }
    }
    HeldFact {
        kind: "property".into(),
        fact_type,
        name,
        reason: HeldReason::Conflict,
        confidence: None,
        provenance: dropped.1,
        detail: Some(detail),
        ends: Default::default(),
    }
}

/// The provenance among `provs` that states `v` (its quote holds the value), else the
/// first one.
fn value_prov(provs: &[Provenance], v: &Value) -> Option<Provenance> {
    let text = v.as_str().map_or_else(|| v.to_string(), str::to_string);
    let text = super::identity::normalize(&text);
    let states = |p: &&Provenance| {
        !text.is_empty()
            && p.evidence
                .as_deref()
                .is_some_and(|q| super::identity::normalize(q).contains(&text))
    };
    provs.iter().find(states).or(provs.first()).cloned()
}

/// Two values of one property that disagree, each with where it was stated.
pub(super) struct Clash {
    pub property: String,
    pub kept: (Value, Option<Provenance>),
    pub dropped: (Value, Option<Provenance>),
}

impl Clash {
    pub fn file(&self, dropped: bool) -> String {
        place(if dropped {
            &self.dropped.1
        } else {
            &self.kept.1
        })
        .unwrap_or_default()
    }

    /// The hold of the dropped value. A part without a file (a sheet, a page) is named
    /// by its place in the document.
    pub fn into_hold(self, fact_type: String, name: String) -> HeldFact {
        let files = [
            ("kept_file", place(&self.kept.1)),
            ("dropped_file", place(&self.dropped.1)),
        ];
        let mut h = conflict_hold(fact_type, name, &self.property, self.kept, self.dropped);
        if let Some(Value::Object(o)) = h.detail.as_mut() {
            for (k, f) in files {
                if let Some(f) = f {
                    o.entry(k).or_insert(json!(f));
                }
            }
        }
        h
    }
}

/// Where each property value of the merged facts was stated. A fact's own values come
/// from its own provenances (the first `own` ones); a value a later part filled in is
/// recorded in `filled`. Only those are stored, so a merge keeps no copy per value.
#[derive(Default)]
pub(super) struct Origins {
    own: Vec<usize>,
    filled: HashMap<(usize, String), Provenance>,
}

impl Origins {
    /// Registers the next merged fact, which states its values in its `n` provenances.
    pub fn push(&mut self, n: usize) {
        self.own.push(n);
    }

    fn of(
        &self,
        pos: usize,
        property: &str,
        provs: &[Provenance],
        v: &Value,
    ) -> Option<Provenance> {
        if let Some(p) = self.filled.get(&(pos, property.to_string())) {
            return Some(p.clone());
        }
        let own = self
            .own
            .get(pos)
            .copied()
            .unwrap_or(provs.len())
            .min(provs.len());
        value_prov(&provs[..own], v)
    }

    /// Folds the `incoming` values of a fact stated in `in_provs` into the values of
    /// merged fact `pos` (stated in `provs`). The first value is kept; one that `same_value`
    /// matches is no clash; a multi-valued property (`multi`, or two arrays) takes the
    /// union; a value only one side has is filled in. `skip` properties are left as they
    /// are (names, which become aliases). Returns the clashes.
    #[allow(clippy::too_many_arguments)]
    pub fn fold(
        &mut self,
        pos: usize,
        props: &mut BTreeMap<String, Value>,
        provs: &[Provenance],
        incoming: BTreeMap<String, Value>,
        in_provs: &[Provenance],
        skip: impl Fn(&str) -> bool,
        multi: impl Fn(&str) -> bool,
    ) -> Vec<Clash> {
        let mut clashes = Vec::new();
        for (k, v) in incoming {
            if v.is_null() {
                continue;
            }
            let Some(old) = props.get_mut(&k).filter(|o| !o.is_null()) else {
                if let Some(p) = value_prov(in_provs, &v) {
                    self.filled.insert((pos, k.clone()), p);
                }
                props.insert(k, v);
                continue;
            };
            if same_value(old, &v) || skip(&k) {
                continue;
            }
            if multi(&k) || (old.is_array() && v.is_array()) {
                union(old, v);
                continue;
            }
            let kept = (old.clone(), self.of(pos, &k, provs, old));
            let dropped_prov = value_prov(in_provs, &v);
            clashes.push(Clash {
                property: k,
                kept,
                dropped: (v, dropped_prov),
            });
        }
        clashes
    }
}

/// Adds the items of `v` that `old` lacks, making `old` an array.
fn union(old: &mut Value, v: Value) {
    if !old.is_array() {
        *old = Value::Array(vec![old.take()]);
    }
    let Value::Array(items) = old else { return };
    let new = match v {
        Value::Array(a) => a,
        other => vec![other],
    };
    for x in new {
        if !items.iter().any(|y| same_value(y, &x)) {
            items.push(x);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::{merge_parts, OntologyIR};
    use serde_json::{json, Value};
    use std::time::Instant;

    /// One part read from `file`: a schema of `Person` (keyed by email, `tags` an array) and
    /// `WORKS_AT`, `rows` as Person entities and `rels` as `WORKS_AT` relations.
    fn part(file: &str, salary_type: &str, people: Vec<Value>, rels: Vec<Value>) -> OntologyIR {
        let prov = |q: &str| json!([{"modality": "text", "evidence": q, "file": file}]);
        let entities: Vec<Value> = people
            .into_iter()
            .map(|p| {
                let q = p["quote"].as_str().unwrap_or_default().to_string();
                json!({"id": p["id"], "type": p.get("type").cloned().unwrap_or(json!("Person")),
                       "properties": p["properties"], "provenance": prov(&q)})
            })
            .collect();
        let relations: Vec<Value> = rels
            .into_iter()
            .map(|r| {
                let q = r["quote"].as_str().unwrap_or_default().to_string();
                json!({"id": r["id"], "type": "WORKS_AT", "source_id": r["source_id"],
                       "target_id": r["target_id"], "properties": r["properties"],
                       "provenance": prov(&q)})
            })
            .collect();
        serde_json::from_value(json!({
            "meta": {"input_modality": "text", "schema_mode": "strict",
                     "extraction_strategy": "schema_driven", "cache_hit": false,
                     "provider": "offline", "model_used": "deterministic", "elapsed_ms": 0},
            "schema": {
                "entity_types": [
                    {"name": "Person", "keys": ["email"], "properties": {
                        "email": {"type": "string"}, "name": {"type": "string"},
                        "title": {"type": "string"}, "salary": {"type": salary_type},
                        "tags": {"type": "array"}}},
                    {"name": "Company", "keys": ["name"], "properties": {"name": {"type": "string"}}}
                ],
                "relation_types": [{"name": "WORKS_AT", "source": "Person", "target": "Company",
                                    "properties": {"since": {"type": "string"}}}]
            },
            "entities": entities,
            "relations": relations,
            "source": {"title": file, "kind": "text"}
        }))
        .unwrap()
    }

    fn person(id: &str, props: Value, quote: &str) -> Value {
        json!({"id": id, "properties": props, "quote": quote})
    }

    fn held_pairs(ir: &OntologyIR) -> Vec<(String, String)> {
        let mut v: Vec<_> = ir
            .held
            .iter()
            .map(|h| (h.fact_type.clone(), h.reason.as_str().to_string()))
            .collect();
        v.sort();
        v
    }

    #[test]
    fn differing_values_of_one_key_are_held_and_the_first_part_wins() {
        let crm = part(
            "crm.csv",
            "integer",
            vec![person(
                "p1",
                json!({"email": "alice@acme.example", "name": "Alice Kim", "title": "CTO", "salary": 250000}),
                "alice@acme.example,Alice Kim,CTO,250000",
            )],
            vec![],
        );
        let hr = part(
            "hr.csv",
            "integer",
            vec![person(
                "p1",
                json!({"email": "alice@acme.example", "name": "Alice Kim", "title": "Engineer", "salary": 100000}),
                "alice@acme.example,Alice Kim,Engineer,100000",
            )],
            vec![],
        );
        let ir = merge_parts(vec![crm, hr]).unwrap();
        assert_eq!(ir.entities.len(), 1);
        assert_eq!(ir.entities[0].properties["title"], json!("CTO"));
        assert_eq!(
            held_pairs(&ir),
            vec![
                ("Person.salary".to_string(), "conflict".to_string()),
                ("Person.title".to_string(), "conflict".to_string())
            ]
        );
        let title = ir
            .held
            .iter()
            .find(|h| h.fact_type == "Person.title")
            .unwrap();
        let d = title.detail.as_ref().unwrap();
        assert_eq!(d["kept"], json!("CTO"));
        assert_eq!(d["kept_file"], json!("crm.csv"));
        assert_eq!(
            d["kept_evidence"],
            json!("alice@acme.example,Alice Kim,CTO,250000")
        );
        assert_eq!(d["dropped"], json!("Engineer"));
        assert_eq!(d["dropped_file"], json!("hr.csv"));
        assert_eq!(
            d["dropped_evidence"],
            json!("alice@acme.example,Alice Kim,Engineer,100000")
        );
        assert_eq!(
            title.provenance.as_ref().unwrap().doc.file.as_deref(),
            Some("hr.csv")
        );
    }

    #[test]
    fn values_that_differ_only_in_form_are_not_conflicts() {
        let a = part(
            "a.csv",
            "integer",
            vec![person(
                "p1",
                json!({"email": "jose@acme.example", "name": "Jos\u{e9}", "city": "Jos\u{e9}",
                       "salary": 100000, "tags": ["x", "y"]}),
                "jose",
            )],
            vec![],
        );
        let b = part(
            "b.csv",
            "integer",
            vec![person(
                "p1",
                json!({"email": "jose@acme.example", "name": "Jose\u{301}", "city": " Jose\u{301} ",
                       "salary": "100000", "tags": ["y", "z"]}),
                "jose",
            )],
            vec![],
        );
        let ir = merge_parts(vec![a, b]).unwrap();
        assert!(ir.held.is_empty(), "held: {:?}", ir.held);
        assert_eq!(ir.entities.len(), 1);
        assert_eq!(ir.entities[0].properties["salary"], json!(100000));
        assert_eq!(ir.entities[0].properties["tags"], json!(["x", "y", "z"]));
    }

    #[test]
    fn a_relation_property_conflict_is_held_and_an_identical_relation_merges() {
        let co = |id: &str| json!({"id": id, "type": "Company", "properties": {"name": "Acme"}, "quote": "Acme"});
        let alice = person(
            "p1",
            json!({"email": "alice@acme.example", "name": "Alice Kim"}),
            "alice",
        );
        let bob = person(
            "p2",
            json!({"email": "bob@acme.example", "name": "Bob Lee"}),
            "bob",
        );
        let rel = |id: &str, src: &str, since: &str| {
            json!({"id": id, "source_id": src, "target_id": "c1",
                   "properties": {"since": since}, "quote": format!("{src} since {since}")})
        };
        let a = part(
            "a.csv",
            "integer",
            vec![alice.clone(), bob.clone(), co("c1")],
            vec![rel("r1", "p1", "2019"), rel("r2", "p2", "2020")],
        );
        let b = part(
            "b.csv",
            "integer",
            vec![alice, bob, co("c1")],
            vec![rel("r1", "p1", "2021"), rel("r2", "p2", "2020")],
        );
        let ir = merge_parts(vec![a, b]).unwrap();
        assert_eq!(ir.relations.len(), 2);
        assert_eq!(
            held_pairs(&ir),
            vec![("WORKS_AT.since".to_string(), "conflict".to_string())]
        );
        let h = &ir.held[0];
        assert_eq!(h.kind, "property");
        assert_eq!(h.name, "Alice Kim -> Acme");
        let d = h.detail.as_ref().unwrap();
        assert_eq!(
            (d["kept"].clone(), d["dropped"].clone()),
            (json!("2019"), json!("2021"))
        );
        assert_eq!(
            (d["kept_file"].clone(), d["dropped_file"].clone()),
            (json!("a.csv"), json!("b.csv"))
        );
        let same = ir.relations.iter().find(|r| r.source_id == "p2").unwrap();
        let files: Vec<_> = same
            .provenance
            .iter()
            .map(|p| p.doc.file.clone().unwrap())
            .collect();
        assert_eq!(files, vec!["a.csv", "b.csv"]);
    }

    #[test]
    fn a_property_declared_with_two_datatypes_adds_one_warning() {
        let alice = person("p1", json!({"email": "alice@acme.example"}), "alice");
        let a = part("a.csv", "integer", vec![alice.clone()], vec![]);
        let b = part("b.csv", "string", vec![alice], vec![]);
        let ir = merge_parts(vec![a, b]).unwrap();
        assert_eq!(
            ir.meta.warnings,
            vec!["schema: Person.salary is integer in a.csv but string in b.csv; kept integer"]
        );
        let person = ir
            .schema
            .entity_types
            .iter()
            .find(|t| t.name == "Person")
            .unwrap();
        assert_eq!(person.properties["salary"].prop_type, "integer");
    }

    #[test]
    fn fifty_thousand_relations_a_part_merge_in_linear_time() {
        const N: usize = 50_000;
        let co =
            json!({"id": "c1", "type": "Company", "properties": {"name": "Acme"}, "quote": "Acme"});
        let build = |file: &str, offset: usize| {
            let rels: Vec<Value> = (offset..offset + N)
                .map(|i| {
                    json!({"id": format!("r{i}"), "source_id": "p1", "target_id": "c1",
                           "properties": {"since": "2020"}, "quote": "q"})
                })
                .collect();
            let mut ir = part(
                file,
                "integer",
                vec![
                    person("p1", json!({"email": "a@acme.example", "name": "A"}), "a"),
                    co.clone(),
                ],
                rels,
            );
            // Distinct relation types so the two halves overlap on N / 2 of them.
            for (r, i) in ir.relations.iter_mut().zip(offset..) {
                r.relation_type = format!("REL_{i}");
            }
            ir
        };
        let (a, b) = (build("a.csv", 0), build("b.csv", N / 2));
        let start = Instant::now();
        let ir = merge_parts(vec![a, b]).unwrap();
        let took = start.elapsed();
        assert_eq!(ir.relations.len(), 75_000);
        assert!(ir.held.is_empty());
        assert!(took.as_secs_f64() < 5.0, "merge took {took:?}");
    }
}
