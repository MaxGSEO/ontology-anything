//! A property `same_as` that adds a rule one side did not state, or that leaves the
//! relation with no possible pair.
//!
//! Meta Ontology Lean (MOL-138) drops a property `same` mapping in that case. Nothing is
//! proved here and the schema is still accepted: the check only reads the rules written
//! on the schema (no Lean, no individuals). Call it on the schema as written, before
//! `expand_inheritance`, so a rule is named where it stands.
//!
//! Compared, each once, for a pair of relations joined by `same_as`: domain, range,
//! subproperty, functionality, inverse functionality, symmetry, transitivity,
//! irreflexivity, asymmetry and property disjointness. The subject classes of the pair
//! (and, separately, the value classes) are an empty intersection when two of them are
//! disjoint; that is `no_pair`. A domain disjoint from a range is not `no_pair`, and the
//! two ends of one relation may be different classes.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use tracing::info;

use super::{Cardinality, ConstraintKind, OntologySchema};

/// One `same_as` pair whose join adds a rule or leaves no possible pair.
/// `relations` is the two names, sorted. `added` uses the order
/// domain, range, subproperty, functional, inverse_functional, symmetric, transitive,
/// irreflexive, asymmetric, property_disjoint, no_pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropertyRuleAdded {
    pub relations: Vec<String>,
    pub added: Vec<String>,
}

/// What [`find`] found, and the same lines as `meta.warnings`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PropertyRules {
    pub items: Vec<PropertyRuleAdded>,
    pub warnings: Vec<String>,
}

const ADDED_ORDER: [&str; 11] = [
    "domain",
    "range",
    "subproperty",
    "functional",
    "inverse_functional",
    "symmetric",
    "transitive",
    "irreflexive",
    "asymmetric",
    "property_disjoint",
    "no_pair",
];

/// Finds property `same_as` pairs that add a rule or leave no possible pair.
pub fn find(schema: &OntologySchema) -> PropertyRules {
    let started = std::time::Instant::now();
    let found = Judge::new(schema).report();
    if !found.items.is_empty() {
        info!(
            count = found.items.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "property same_as adds a rule or leaves no possible pair"
        );
    }
    found
}

/// Copies a result computed before inheritance, or computes one from `schema` when the
/// caller had none (a Turtle file read with no `--schema`, whose `owl:equivalentProperty`
/// never passed through [`crate::cli::load_schema_with_lineage`]).
pub fn apply(
    warnings: &mut Vec<String>,
    slot: &mut Vec<PropertyRuleAdded>,
    precomputed: &[PropertyRuleAdded],
    schema: &OntologySchema,
) {
    if !precomputed.is_empty() {
        *slot = precomputed.to_vec();
        return;
    }
    let found = find(schema);
    if found.items.is_empty() {
        return;
    }
    *slot = found.items;
    for w in found.warnings {
        if !warnings.contains(&w) {
            warnings.push(w);
        }
    }
}

struct Judge<'a> {
    schema: &'a OntologySchema,
    class_root: Vec<usize>,
    rel_root: Vec<usize>,
    class_name: HashMap<&'a str, usize>,
    class_iri: HashMap<&'a str, usize>,
    rel_name: HashMap<&'a str, usize>,
    rel_iri: HashMap<&'a str, usize>,
}

impl<'a> Judge<'a> {
    fn new(schema: &'a OntologySchema) -> Self {
        let class_name = index_names(schema.entity_types.iter().map(|e| e.name.as_str()));
        let rel_name = index_names(schema.relation_types.iter().map(|r| r.name.as_str()));
        let mut class_iri: HashMap<&str, usize> = HashMap::new();
        let mut rel_iri: HashMap<&str, usize> = HashMap::new();
        let mut class_parent = UnionFind::new(schema.entity_types.len());
        let mut rel_parent = UnionFind::new(schema.relation_types.len());
        for (i, e) in schema.entity_types.iter().enumerate() {
            if let Some(iri) = e.iri.as_deref().and_then(non_empty) {
                if let Some(j) = class_iri.insert(iri, i) {
                    class_parent.union(i, j);
                }
            }
        }
        for (i, r) in schema.relation_types.iter().enumerate() {
            if let Some(iri) = r.iri.as_deref().and_then(non_empty) {
                rel_iri.insert(iri, i);
            }
        }
        for (i, e) in schema.entity_types.iter().enumerate() {
            for alias in &e.same_as {
                let Some(alias) = non_empty(alias) else {
                    continue;
                };
                if let Some(&j) = class_name.get(alias).or_else(|| class_iri.get(alias)) {
                    class_parent.union(i, j);
                }
            }
        }
        for (i, r) in schema.relation_types.iter().enumerate() {
            for alias in &r.same_as {
                let Some(alias) = non_empty(alias) else {
                    continue;
                };
                if let Some(&j) = rel_name.get(alias).or_else(|| rel_iri.get(alias)) {
                    rel_parent.union(i, j);
                }
            }
        }
        Self {
            schema,
            class_root: class_parent.freeze(),
            rel_root: rel_parent.freeze(),
            class_name,
            class_iri,
            rel_name,
            rel_iri,
        }
    }

    fn report(&self) -> PropertyRules {
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let n = self.schema.relation_types.len();
        for i in 0..n {
            for j in (i + 1)..n {
                if self.rel_root[i] == self.rel_root[j] {
                    let (a, b) = if self.rel(i).name <= self.rel(j).name {
                        (i, j)
                    } else {
                        (j, i)
                    };
                    pairs.push((a, b));
                }
            }
        }
        pairs.sort_by(|&(a, b), &(c, d)| {
            self.rel(a)
                .name
                .cmp(&self.rel(c).name)
                .then_with(|| self.rel(b).name.cmp(&self.rel(d).name))
        });
        pairs.dedup();
        let mut out = PropertyRules::default();
        for (a, b) in pairs {
            let added = self.added(a, b);
            if added.is_empty() {
                continue;
            }
            let relations = vec![self.rel(a).name.clone(), self.rel(b).name.clone()];
            out.warnings
                .push(warning(&relations[0], &relations[1], &added));
            out.items.push(PropertyRuleAdded { relations, added });
        }
        out
    }

    fn added(&self, a: usize, b: usize) -> Vec<String> {
        let mut names = Vec::new();
        if self.adds_end(a, b, true) || self.adds_end(b, a, true) {
            names.push("domain");
        }
        if self.adds_end(a, b, false) || self.adds_end(b, a, false) {
            names.push("range");
        }
        if self.adds_sub(a, b) || self.adds_sub(b, a) {
            names.push("subproperty");
        }
        let (fa, ia) = self.flags(a);
        let (fb, ib) = self.flags(b);
        if fa != fb {
            names.push("functional");
        }
        if ia != ib {
            names.push("inverse_functional");
        }
        for (kind, label) in [
            (ConstraintKind::Symmetric, "symmetric"),
            (ConstraintKind::Transitive, "transitive"),
            (ConstraintKind::Irreflexive, "irreflexive"),
            (ConstraintKind::Asymmetric, "asymmetric"),
        ] {
            if self.has_kind(a, kind) != self.has_kind(b, kind) {
                names.push(label);
            }
        }
        if self.adds_disjoint(a, b) || self.adds_disjoint(b, a) {
            names.push("property_disjoint");
        }
        if self.no_pair(a, b) {
            names.push("no_pair");
        }
        names.sort_by_key(|n| {
            ADDED_ORDER
                .iter()
                .position(|s| s == n)
                .unwrap_or(usize::MAX)
        });
        names.into_iter().map(str::to_string).collect()
    }

    fn rel(&self, i: usize) -> &super::RelationTypeDef {
        &self.schema.relation_types[i]
    }

    fn resolve_class(&self, token: &str) -> Option<usize> {
        let token = token.trim();
        if token.is_empty() || token == "*" {
            return None;
        }
        self.class_name
            .get(token)
            .or_else(|| self.class_iri.get(token))
            .copied()
    }

    fn resolve_rel(&self, token: &str) -> Option<usize> {
        let token = token.trim();
        if token.is_empty() {
            return None;
        }
        self.rel_name
            .get(token)
            .or_else(|| self.rel_iri.get(token))
            .copied()
    }

    fn end_of(&self, name: &str) -> Option<End> {
        let name = name.trim();
        if name.is_empty() || name == "*" {
            return None;
        }
        Some(match self.resolve_class(name) {
            Some(i) => End::Class(i),
            None => End::Raw(name.to_string()),
        })
    }

    fn adds_end(&self, s: usize, r: usize, domain: bool) -> bool {
        let side = |i: usize| {
            if domain {
                self.end_of(&self.rel(i).source)
            } else {
                self.end_of(&self.rel(i).target)
            }
        };
        let Some(needed) = side(s) else {
            return false;
        };
        match side(r) {
            None => true,
            Some(holder) => !self.covers(&holder, &needed),
        }
    }

    /// `holder` already states `needed`: it is the same class, or it is narrower
    /// (itself or an equivalent is a subclass of `needed`).
    fn covers(&self, holder: &End, needed: &End) -> bool {
        match (holder, needed) {
            (End::Class(h), End::Class(n)) => {
                self.class_root[*h] == self.class_root[*n] || self.is_subclass(*h, *n)
            }
            (End::Raw(h), End::Raw(n)) => h == n,
            _ => false,
        }
    }

    fn is_subclass(&self, child: usize, ancestor: usize) -> bool {
        if self.class_root[child] == self.class_root[ancestor] {
            return false;
        }
        let mut seen = HashSet::new();
        let mut stack = Vec::new();
        for e in self.class_members(child) {
            if let Some(p) = self.class_parent(e) {
                stack.push(p);
            }
        }
        while let Some(c) = stack.pop() {
            if !seen.insert(self.class_root[c]) {
                continue;
            }
            if self.class_root[c] == self.class_root[ancestor] {
                return true;
            }
            for e in self.class_members(c) {
                if let Some(p) = self.class_parent(e) {
                    stack.push(p);
                }
            }
        }
        false
    }

    fn class_parent(&self, i: usize) -> Option<usize> {
        self.schema.entity_types[i]
            .subclass_of
            .as_deref()
            .and_then(|n| self.resolve_class(n))
    }

    fn class_members(&self, i: usize) -> Vec<usize> {
        let root = self.class_root[i];
        (0..self.class_root.len())
            .filter(|&j| self.class_root[j] == root)
            .collect()
    }

    fn rel_parent(&self, i: usize) -> Option<usize> {
        self.schema.relation_types[i]
            .subclass_of
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|n| self.resolve_rel(n))
    }

    fn rel_members(&self, i: usize) -> Vec<usize> {
        let root = self.rel_root[i];
        (0..self.rel_root.len())
            .filter(|&j| self.rel_root[j] == root)
            .collect()
    }

    /// Roots of the parents of `rel`, following `same_as` and each parent's own parents.
    fn rel_ancestors(&self, rel: usize) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        let mut stack = Vec::new();
        if let Some(p) = self.rel_parent(rel) {
            stack.push(p);
        }
        while let Some(r) = stack.pop() {
            if !out.insert(self.rel_root[r]) {
                continue;
            }
            for m in self.rel_members(r) {
                if let Some(p) = self.rel_parent(m) {
                    stack.push(p);
                }
            }
        }
        out
    }

    fn adds_sub(&self, s: usize, r: usize) -> bool {
        let Some(declared) = self.schema.relation_types[s]
            .subclass_of
            .as_deref()
            .filter(|n| !n.is_empty())
        else {
            return false;
        };
        match self.resolve_rel(declared) {
            Some(p) => !self.rel_ancestors(r).contains(&self.rel_root[p]),
            None => !self.ancestor_text(r, declared),
        }
    }

    fn ancestor_text(&self, rel: usize, text: &str) -> bool {
        for root in self.rel_ancestors(rel) {
            for m in self.rel_members_of_root(root) {
                let rt = self.rel(m);
                if rt.name == text || rt.iri.as_deref() == Some(text) {
                    return true;
                }
                if rt.subclass_of.as_deref() == Some(text) {
                    return true;
                }
            }
        }
        false
    }

    fn rel_members_of_root(&self, root: usize) -> Vec<usize> {
        (0..self.rel_root.len())
            .filter(|&j| self.rel_root[j] == root)
            .collect()
    }

    fn flags(&self, rel: usize) -> (bool, bool) {
        let mut single_target = false;
        let mut single_source = false;
        let mut take = |c: Cardinality| {
            single_target |= c.single_target();
            single_source |= c.single_source();
        };
        if let Some(c) = self
            .rel(rel)
            .cardinality
            .as_deref()
            .and_then(Cardinality::parse)
        {
            take(c);
        }
        let name = self.rel(rel).name.as_str();
        let iri = self.rel(rel).iri.as_deref();
        for c in &self.schema.constraints {
            if ConstraintKind::parse(&c.kind) != Some(ConstraintKind::Cardinality) {
                continue;
            }
            if c.target != name && Some(c.target.as_str()) != iri {
                continue;
            }
            if let Some(card) = c
                .params
                .get("cardinality")
                .and_then(|v| v.as_str())
                .and_then(Cardinality::parse)
            {
                take(card);
            }
        }
        (single_target, single_source)
    }

    fn has_kind(&self, rel: usize, kind: ConstraintKind) -> bool {
        let name = self.rel(rel).name.as_str();
        let iri = self.rel(rel).iri.as_deref();
        self.schema.constraints.iter().any(|c| {
            ConstraintKind::parse(&c.kind) == Some(kind)
                && (c.target == name || Some(c.target.as_str()) == iri)
        })
    }

    fn adds_disjoint(&self, s: usize, r: usize) -> bool {
        let have_roots = self.disjoint_roots(r);
        let have_raw = self.disjoint_raw(r);
        for token in &self.rel(s).disjoint_with {
            let Some(token) = non_empty(token) else {
                continue;
            };
            match self.resolve_rel(token) {
                Some(j) => {
                    if !have_roots.contains(&self.rel_root[j]) {
                        return true;
                    }
                }
                None => {
                    if !have_raw.contains(token) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn disjoint_roots(&self, rel: usize) -> BTreeSet<usize> {
        self.rel(rel)
            .disjoint_with
            .iter()
            .filter_map(|t| self.resolve_rel(t))
            .map(|j| self.rel_root[j])
            .collect()
    }

    fn disjoint_raw(&self, rel: usize) -> BTreeSet<&str> {
        self.rel(rel)
            .disjoint_with
            .iter()
            .filter_map(|t| non_empty(t))
            .filter(|t| self.resolve_rel(t).is_none())
            .collect()
    }

    /// The subject classes of the pair, or the value classes, contain two disjoint classes.
    fn no_pair(&self, a: usize, b: usize) -> bool {
        self.position_empty(
            self.end_of(&self.rel(a).source),
            self.end_of(&self.rel(b).source),
        ) || self.position_empty(
            self.end_of(&self.rel(a).target),
            self.end_of(&self.rel(b).target),
        )
    }

    fn position_empty(&self, a: Option<End>, b: Option<End>) -> bool {
        match (a, b) {
            (Some(End::Class(x)), Some(End::Class(y))) => self.classes_disjoint(x, y),
            (Some(End::Class(x)), Some(End::Raw(y))) | (Some(End::Raw(y)), Some(End::Class(x))) => {
                self.raw_disjoint_class(x, &y)
            }
            _ => false,
        }
    }

    fn classes_disjoint(&self, a: usize, b: usize) -> bool {
        if self.class_root[a] == self.class_root[b] {
            return false;
        }
        let left = self.upward(a);
        let right = self.upward(b);
        for &x in &left {
            for &y in &right {
                if self.declares_disjoint(x, y) || self.declares_disjoint(y, x) {
                    return true;
                }
            }
        }
        false
    }

    fn upward(&self, class: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = self.class_members(class);
        while let Some(c) = stack.pop() {
            if !seen.insert(c) {
                continue;
            }
            out.push(c);
            if let Some(p) = self.class_parent(c) {
                stack.extend(self.class_members(p));
            }
        }
        out
    }

    fn declares_disjoint(&self, class: usize, other: usize) -> bool {
        self.schema.entity_types[class]
            .disjoint_with
            .iter()
            .filter_map(|t| self.resolve_class(t))
            .any(|j| self.class_root[j] == self.class_root[other])
    }

    fn raw_disjoint_class(&self, class: usize, raw: &str) -> bool {
        self.upward(class).into_iter().any(|c| {
            self.schema.entity_types[c]
                .disjoint_with
                .iter()
                .any(|t| t == raw)
        })
    }
}

enum End {
    Class(usize),
    Raw(String),
}

fn index_names<'a>(names: impl Iterator<Item = &'a str>) -> HashMap<&'a str, usize> {
    let mut out = HashMap::new();
    for (i, name) in names.enumerate() {
        out.entry(name).or_insert(i);
    }
    out
}

fn non_empty(s: &str) -> Option<&str> {
    let s = s.trim();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn warning(a: &str, b: &str, added: &[String]) -> String {
    format!("same_as of '{a}' and '{b}' adds {}", english_list(added))
}

fn english_list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [a, b] => format!("{a} and {b}"),
        _ => {
            let (last, rest) = items.split_last().unwrap();
            format!("{}, and {last}", rest.join(", "))
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    fn union(&mut self, a: usize, b: usize) {
        let a = self.find(a);
        let b = self.find(b);
        if a != b {
            self.parent[b] = a;
        }
    }

    fn freeze(mut self) -> Vec<usize> {
        let n = self.parent.len();
        let mut root = vec![0; n];
        for i in 0..n {
            root[i] = self.find(i);
        }
        root
    }
}
