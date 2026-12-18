//! Schema rules that cannot all be kept: entity types no entity can belong to, relation
//! types no relation can have, and properties no value fits.
//!
//! [`crate::pipeline::validator::validate_graph`] says what each rule means here. A type is
//! reported only when every entity of it, or of a type below it, breaks a rule there, and
//! each report names a minimal set of rules: leave any one of them out and the rest can be
//! kept together. `subclass_of` links and declared value types are taken as given and are
//! not listed. Meta Ontology Lean (MOL-134) proves the same property of its own findings
//! with counter-models; nothing is proved here.
//!
//! Compared: `relation_count` and `cardinality` along both hierarchies, relation ends,
//! `range`, `enum` and `pattern` on one property, types that need a partner of a type
//! that is itself empty, and self edges required by `self` or `reflexive` and forbidden
//! by `irreflexive` on the same relation or a super-property. Two patterns, or a pattern and a range, are not compared (one
//! `debug` line), nor are `less_than`, `inverse_of`, `property_chain`, `symmetric`,
//! `disjoint_with` or the summed minimums of several relations.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tracing::{debug, info};

use super::{constraint_pattern, Cardinality, ConstraintKind, OntologySchema, PropertyDef};
use crate::pipeline::relation_counts::CountRule;
use crate::pipeline::validator::{enum_allows, in_range, value_matches_type};

/// One entry of `meta.schema_contradictions`. Without `property`, nothing can be of `type`;
/// with it, entities of `type` can exist but `property` can hold no value. Each of `rules`
/// is written as the schema writes it: an entry of `constraints[]` (`{kind, target,
/// params}`), or the key of a type (`{"relation_type": "RUNS", "source": "Person"}`,
/// `{"entity_type": "Lead", "property": "age", "required": true}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchemaContradiction {
    #[serde(rename = "type")]
    pub type_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub property: Option<String>,
    pub rules: Vec<Value>,
}

/// What [`find`] found, and the same as `meta.warnings` lines.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Contradictions {
    pub items: Vec<SchemaContradiction>,
    pub warnings: Vec<String>,
}

/// Contradictions explained for one schema; the rest are counted in one last line.
const MAX_EXPLAINED: usize = 100;

/// Finds the contradictions of `schema`. Call it on the schema as written, before
/// `expand_inheritance`, so that a rule is named where it stands and not on every subtype
/// that inherits it.
pub fn find(schema: &OntologySchema) -> Contradictions {
    let started = std::time::Instant::now();
    let solver = Solver::new(schema);
    let mut found = solver.explain();
    self_clashes(schema, &solver.trees[RELATION], &mut found);
    if !found.items.is_empty() {
        info!(
            count = found.items.len(),
            rules = solver.rules.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "schema rules that cannot all be kept"
        );
    }
    found
}

/// A required self edge also belongs to every super-property of its relation.
fn self_clashes(schema: &OntologySchema, relations: &Tree<'_>, out: &mut Contradictions) {
    let mut irreflexive = HashMap::new();
    for c in &schema.constraints {
        if ConstraintKind::parse(&c.kind) == Some(ConstraintKind::Irreflexive) {
            if let Some(&r) = relations.index.get(c.target.trim()) {
                irreflexive.entry(r).or_insert(c);
            }
        }
    }
    if irreflexive.is_empty() {
        return;
    }
    let mut reported = HashSet::new();
    let mut left = 0;
    for c in &schema.constraints {
        let name = c.target.trim();
        let (relation, what, item) = match ConstraintKind::parse(&c.kind) {
            Some(ConstraintKind::SelfRelation) => {
                let Some(relation) = c.self_relation() else {
                    continue;
                };
                (relation, "type", "entity")
            }
            Some(ConstraintKind::Reflexive) => (name, "relation type", "relation"),
            _ => continue,
        };
        let Some(&r) = relations.index.get(relation) else {
            continue;
        };
        let Some(forbidden) = relations.up(r).find_map(|a| irreflexive.get(&a)) else {
            continue;
        };
        if what == "relation type" && forbidden.target.trim() == name {
            // Validation refuses a direct reflexive/irreflexive declaration.
            continue;
        }
        if !reported.insert((what, name, relation, forbidden.target.trim())) {
            continue;
        }
        if out.items.len() >= MAX_EXPLAINED {
            left += 1;
            continue;
        }
        out.items.push(SchemaContradiction {
            type_name: name.into(),
            property: None,
            rules: vec![json!(c), json!(forbidden)],
        });
        out.warnings.push(format!(
            "{what} '{name}' can have no valid {item}: {} requires a self edge in '{relation}', and '{}' is irreflexive; remove or change one of these rules",
            c.kind, forbidden.target.trim()
        ));
    }
    if left > 0 {
        out.warnings
            .push(format!("{left} more self-edge contradictions were found"));
    }
}

/// A `subclass_of` forest. `order` lists a type before its subtypes, and the types below
/// `t` (with `t`) are `order[start[t]..end[t]]`.
struct Tree<'a> {
    names: Vec<&'a str>,
    index: HashMap<&'a str, usize>,
    parent: Vec<Option<usize>>,
    order: Vec<usize>,
    start: Vec<usize>,
    end: Vec<usize>,
}

impl<'a> Tree<'a> {
    fn new(types: impl Iterator<Item = (&'a str, Option<&'a str>)>) -> Self {
        let types: Vec<_> = types.collect();
        let names: Vec<&str> = types.iter().map(|(n, _)| *n).collect();
        let mut index = HashMap::with_capacity(names.len());
        for (i, n) in names.iter().enumerate() {
            index.entry(*n).or_insert(i);
        }
        let mut parent: Vec<Option<usize>> = types
            .iter()
            .map(|(_, p)| p.and_then(|p| index.get(p).copied()))
            .collect();
        let mut children = vec![Vec::new(); names.len()];
        for (i, p) in parent.iter().enumerate() {
            if let Some(p) = p {
                children[*p].push(i);
            }
        }
        let (mut start, mut end) = (vec![usize::MAX; names.len()], vec![0; names.len()]);
        let mut order = Vec::with_capacity(names.len());
        // Roots first. A type no root leads to is in a `subclass_of` cycle, which
        // `validate` rejects: the cycle is cut there only so that the walk ends.
        let roots = (0..names.len()).filter(|&i| parent[i].is_none());
        let mut cut = Vec::new();
        for root in roots.chain(0..names.len()) {
            if start[root] != usize::MAX {
                continue;
            }
            if parent[root].is_some() {
                cut.push(root);
            }
            let mut stack = vec![(root, false)];
            while let Some((t, done)) = stack.pop() {
                if done {
                    end[t] = order.len();
                } else if start[t] == usize::MAX {
                    start[t] = order.len();
                    order.push(t);
                    stack.push((t, true));
                    stack.extend(children[t].iter().rev().map(|&c| (c, false)));
                }
            }
        }
        for c in cut {
            parent[c] = None;
        }
        Self {
            names,
            index,
            parent,
            order,
            start,
            end,
        }
    }

    /// `t` is `ancestor` or below it.
    fn under(&self, t: usize, ancestor: usize) -> bool {
        (self.start[ancestor]..self.end[ancestor]).contains(&self.start[t])
    }

    /// `t`, then its ancestors.
    fn up(&self, t: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(t), |&t| self.parent[t])
    }

    /// `t`, then every type below it.
    fn down(&self, t: usize) -> &[usize] {
        &self.order[self.start[t]..self.end[t]]
    }
}

/// The two kinds of types, as an index: entities and relations.
const ENTITY: usize = 0;
const RELATION: usize = 1;

/// The types every one of several requirements accepts. Each requirement is a type with all
/// its subtypes, so together they are the lowest one, or nothing.
#[derive(Clone, Copy, PartialEq)]
enum Accepts {
    Any,
    Under(usize),
    Nothing,
}

impl Accepts {
    fn and(self, tree: &Tree, t: usize) -> Self {
        match self {
            Self::Any => Self::Under(t),
            Self::Under(u) if tree.under(u, t) => self,
            Self::Under(u) if tree.under(t, u) => Self::Under(t),
            _ => Self::Nothing,
        }
    }
}

/// One rule that can be left out of the schema on its own.
enum Rule<'a> {
    /// Constraint `at`: `relation_count` on entity type `on`.
    Count {
        at: usize,
        on: usize,
        relation: usize,
        class: Option<usize>,
        rule: CountRule<'a>,
    },
    /// `cardinality` of a relation type, or constraint `at`: at most one relation per
    /// source (`one_target`) and/or per target (`one_source`).
    One {
        at: Option<usize>,
        relation: usize,
        one_target: bool,
        one_source: bool,
        written: &'a str,
    },
    /// The `source` or `target` of relation type `relation`.
    End {
        relation: usize,
        target: bool,
        accepts: usize,
    },
    Property {
        at: Option<usize>,
        kind: usize,
        on: usize,
        property: &'a str,
        limit: Limit<'a>,
    },
}

/// What a rule asks of a property. Without a constraint index the rule is the property's own
/// `required` or `enum_values`, which a subtype that declares the property again replaces.
enum Limit<'a> {
    Required,
    Enum(Vec<String>),
    Range(&'a Value),
    Pattern(regex::Regex),
}

/// The types that say something of one property of entities or relations.
#[derive(Default)]
struct Sites {
    /// Sorted by the type's place in [`Tree::order`].
    types: Vec<usize>,
    rules_on: HashMap<usize, Vec<usize>>,
}

/// Why some types are empty, for collecting the rules behind it.
struct Cause {
    rules: Vec<usize>,
    /// Entity types whose subtree had to be empty too.
    needs: Vec<usize>,
    /// Relation types whose emptiness counted.
    needs_relations: Vec<usize>,
}

/// The types that can have no member under a set of rules.
struct Empty {
    /// By kind and type: no entity of exactly this type, no relation of exactly this type.
    dead: [Vec<bool>; 2],
    /// How many of a type and the types below it are dead.
    below: [Vec<usize>; 2],
    /// When each entity type died, so that a cause is explained before what follows from it.
    when: Vec<usize>,
    clock: usize,
}

impl Empty {
    fn kill(&mut self, tree: &Tree, kind: usize, t: usize) -> bool {
        if std::mem::replace(&mut self.dead[kind][t], true) {
            return false;
        }
        if kind == ENTITY {
            self.when[t] = self.clock;
        }
        for a in tree.up(t) {
            self.below[kind][a] += 1;
        }
        true
    }

    /// Nothing can be of type `t` or of a type below it.
    fn is_empty(&self, tree: &Tree, kind: usize, t: usize) -> bool {
        self.below[kind][t] == tree.down(t).len()
    }
}

/// Causes by kind and type, recorded while every rule is on.
#[derive(Default)]
struct Trace {
    causes: Vec<Cause>,
    of: [HashMap<usize, Vec<usize>>; 2],
}

struct Solver<'a> {
    schema: &'a OntologySchema,
    trees: [Tree<'a>; 2],
    rules: Vec<Rule<'a>>,
    /// `source` and `target` rules of each relation type.
    ends: HashMap<usize, Vec<usize>>,
    sites: [BTreeMap<&'a str, Sites>; 2],
}

impl<'a> Solver<'a> {
    fn new(schema: &'a OntologySchema) -> Self {
        let trees = [
            Tree::new(
                schema
                    .entity_types
                    .iter()
                    .map(|t| (t.name.as_str(), t.subclass_of.as_deref())),
            ),
            Tree::new(
                schema
                    .relation_types
                    .iter()
                    .map(|t| (t.name.as_str(), t.subclass_of.as_deref())),
            ),
        ];
        let mut s = Self {
            schema,
            trees,
            rules: Vec::new(),
            ends: HashMap::new(),
            sites: Default::default(),
        };
        s.read_types();
        s.read_constraints();
        for (kind, sites) in s.sites.iter_mut().enumerate() {
            for site in sites.values_mut() {
                site.types.sort_by_key(|&t| s.trees[kind].start[t]);
                site.types.dedup();
            }
        }
        s
    }

    fn read_types(&mut self) {
        let schema = self.schema;
        for (r, rt) in schema.relation_types.iter().enumerate() {
            for (target, ty) in [(false, &rt.source), (true, &rt.target)] {
                if let Some(&accepts) = self.trees[ENTITY].index.get(ty.as_str()) {
                    self.ends.entry(r).or_default().push(self.rules.len());
                    self.rules.push(Rule::End {
                        relation: r,
                        target,
                        accepts,
                    });
                }
            }
            if let Some(written) = rt.cardinality.as_deref() {
                self.push_cardinality(None, r, written);
            }
        }
        let entities = schema.entity_types.iter().map(|t| &t.properties);
        let relations = schema.relation_types.iter().map(|t| &t.properties);
        let declared = entities
            .enumerate()
            .map(|(t, p)| (ENTITY, t, p))
            .chain(relations.enumerate().map(|(t, p)| (RELATION, t, p)));
        for (kind, on, properties) in declared {
            for (property, def) in properties {
                self.sites[kind].entry(property).or_default().types.push(on);
                if def.required {
                    self.push_property(None, kind, on, property, Limit::Required);
                }
                if let Some(values) = &def.enum_values {
                    self.push_property(None, kind, on, property, Limit::Enum(values.clone()));
                }
            }
        }
    }

    fn read_constraints(&mut self) {
        let schema = self.schema;
        for (at, c) in schema.constraints.iter().enumerate() {
            let Some(kind) = ConstraintKind::parse(&c.kind) else {
                continue;
            };
            let (ty, _) = c.split_target();
            let entity = self.trees[ENTITY].index.get(ty).copied();
            let relation = self.trees[RELATION].index.get(ty).copied();
            let limit = match kind {
                ConstraintKind::RelationCount => {
                    let class = c.params.get("class").and_then(Value::as_str);
                    let known = |n: &str| self.trees[ENTITY].index.get(n).copied();
                    if let (Some(on), Some(rule)) = (entity, CountRule::of(c)) {
                        let relation = self.trees[RELATION].index.get(rule.relation).copied();
                        let class = class.map(known);
                        if let (Some(relation), None | Some(Some(_))) = (relation, class) {
                            self.rules.push(Rule::Count {
                                at,
                                on,
                                relation,
                                class: class.flatten(),
                                rule,
                            });
                        }
                    }
                    continue;
                }
                ConstraintKind::Cardinality => {
                    let written = c.params.get("cardinality").and_then(Value::as_str);
                    if let (Some(r), Some(written)) = (relation, written) {
                        self.push_cardinality(Some(at), r, written);
                    }
                    continue;
                }
                ConstraintKind::Required => Limit::Required,
                ConstraintKind::Range => Limit::Range(&c.params),
                ConstraintKind::Enum => Limit::Enum(
                    c.params
                        .get("values")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().map(text_of).collect())
                        .unwrap_or_default(),
                ),
                ConstraintKind::Pattern => match constraint_pattern(&c.params) {
                    Some(Ok(re)) => Limit::Pattern(re),
                    _ => continue,
                },
                _ => continue,
            };
            let Some(property) = c.property() else {
                continue;
            };
            match (entity, relation) {
                (Some(on), None) => self.push_property(Some(at), ENTITY, on, property, limit),
                (None, Some(on)) => self.push_property(Some(at), RELATION, on, property, limit),
                // A name both an entity and a relation type have: which one is meant is
                // not known, so nothing is concluded from the rule.
                _ => {}
            }
        }
    }

    fn push_cardinality(&mut self, at: Option<usize>, relation: usize, written: &'a str) {
        let Some(card) = Cardinality::parse(written) else {
            return;
        };
        if card.single_target() || card.single_source() {
            self.rules.push(Rule::One {
                at,
                relation,
                one_target: card.single_target(),
                one_source: card.single_source(),
                written,
            });
        }
    }

    fn push_property(
        &mut self,
        at: Option<usize>,
        kind: usize,
        on: usize,
        property: &'a str,
        limit: Limit<'a>,
    ) {
        let site = self.sites[kind].entry(property).or_default();
        site.types.push(on);
        site.rules_on.entry(on).or_default().push(self.rules.len());
        self.rules.push(Rule::Property {
            at,
            kind,
            on,
            property,
            limit,
        });
    }

    /// The declaration of `property` that counts for type `t`: its own, else the nearest
    /// ancestor's, as `expand_inheritance` copies it.
    fn declared(&self, kind: usize, t: usize, property: &str) -> Option<(usize, &'a PropertyDef)> {
        let schema = self.schema;
        self.trees[kind].up(t).find_map(|a| {
            let properties = match kind {
                ENTITY => &schema.entity_types[a].properties,
                _ => &schema.relation_types[a].properties,
            };
            properties.get(property).map(|d| (a, d))
        })
    }

    /// The rules that bind `property` on type `t`, nearest first, and its declaration.
    fn property_rules(
        &self,
        kind: usize,
        t: usize,
        property: &str,
        on: &[bool],
    ) -> (Vec<usize>, Option<&'a PropertyDef>) {
        let declared = self.declared(kind, t, property);
        let Some(site) = self.sites[kind].get(property) else {
            return (Vec::new(), None);
        };
        let rules = self.trees[kind]
            .up(t)
            .filter_map(|a| site.rules_on.get(&a).map(|r| (a, r)))
            .flat_map(|(a, rules)| rules.iter().map(move |&r| (a, r)))
            .filter(|&(a, r)| {
                let own = matches!(self.rules[r], Rule::Property { at: None, .. });
                on[r] && (!own || declared.is_some_and(|(d, _)| d == a))
            })
            .map(|(_, r)| r)
            .collect();
        (rules, declared.map(|(_, d)| d))
    }

    /// `(no value fits, a value is required)` for `property` on type `t`.
    fn property_state(&self, kind: usize, t: usize, property: &str, on: &[bool]) -> (bool, bool) {
        let (rules, def) = self.property_rules(kind, t, property, on);
        let limits: Vec<&Limit> = rules.iter().filter_map(|&r| self.limit(r)).collect();
        let required = limits.iter().any(|l| matches!(l, Limit::Required));
        let none = def.is_some_and(|d| !some_value_fits(&d.prop_type, &limits));
        (none, required)
    }

    fn limit(&self, r: usize) -> Option<&Limit<'a>> {
        match &self.rules[r] {
            Rule::Property { limit, .. } => Some(limit),
            _ => None,
        }
    }

    /// The types below `t` (with `t`) whose own rules or declaration can change what
    /// `property` allows.
    fn sites_under(&self, kind: usize, t: usize, property: &str) -> &[usize] {
        let tree = &self.trees[kind];
        let Some(site) = self.sites[kind].get(property) else {
            return &[];
        };
        let from = site
            .types
            .partition_point(|&s| tree.start[s] < tree.start[t]);
        let to = site.types.partition_point(|&s| tree.start[s] < tree.end[t]);
        &site.types[from..to]
    }

    /// The types that cannot have a member when only the rules in `active` hold. Starts
    /// with every type possible and takes types away, so two types that need each other
    /// stay possible.
    fn solve(&self, active: &[usize], mut trace: Option<&mut Trace>) -> Empty {
        let mut on = vec![false; self.rules.len()];
        for &r in active {
            on[r] = true;
        }
        let sizes = [self.trees[0].names.len(), self.trees[1].names.len()];
        let mut empty = Empty {
            dead: sizes.map(|n| vec![false; n]),
            below: sizes.map(|n| vec![0; n]),
            when: vec![0; sizes[ENTITY]],
            clock: 0,
        };
        self.solve_properties(active, &on, &mut empty, &mut trace);
        self.solve_counts(active, &mut empty, &mut trace);
        self.solve_partners(active, &on, &mut empty, &mut trace);
        empty
    }

    /// Required properties no value fits.
    fn solve_properties(
        &self,
        active: &[usize],
        on: &[bool],
        empty: &mut Empty,
        trace: &mut Option<&mut Trace>,
    ) {
        let mut seen: HashSet<(usize, &str, usize)> = HashSet::new();
        for &r in active {
            let Rule::Property {
                kind,
                on: owner,
                property,
                limit,
                ..
            } = &self.rules[r]
            else {
                continue;
            };
            if matches!(limit, Limit::Required) {
                continue;
            }
            for &t in self.sites_under(*kind, *owner, property) {
                if !seen.insert((*kind, property, t)) {
                    continue;
                }
                if self.property_state(*kind, t, property, on) != (true, true) {
                    continue;
                }
                empty.clock += 1;
                let mut members = Vec::new();
                // A subtype with rules of its own for the property is judged by itself.
                let own: HashSet<usize> = self
                    .sites_under(*kind, t, property)
                    .iter()
                    .copied()
                    .filter(|&s| s != t)
                    .collect();
                let tree = &self.trees[*kind];
                let mut i = tree.start[t];
                while i < tree.end[t] {
                    let s = tree.order[i];
                    if own.contains(&s) {
                        i = tree.end[s];
                        continue;
                    }
                    empty.kill(tree, *kind, s);
                    members.push(s);
                    i += 1;
                }
                if let Some(trace) = trace {
                    let (rules, _) = self.property_rules(*kind, t, property, on);
                    trace.add(*kind, &members, rules, Vec::new(), Vec::new());
                }
            }
        }
    }

    /// A minimum above a maximum on the same relation, or on one above it.
    fn solve_counts(&self, active: &[usize], empty: &mut Empty, trace: &mut Option<&mut Trace>) {
        struct Bound {
            rule: usize,
            on: Option<usize>,
            relation: usize,
            class: Option<usize>,
            n: u64,
        }
        let (mut mins, mut maxes): (HashMap<_, Vec<Bound>>, HashMap<_, Vec<Bound>>) =
            Default::default();
        for &r in active {
            match &self.rules[r] {
                Rule::Count {
                    on,
                    relation,
                    class,
                    rule,
                    ..
                } => {
                    for (bounds, n) in [(&mut mins, rule.min), (&mut maxes, rule.max)] {
                        if let Some(n) = n {
                            let key = (rule.incoming, Some(*on));
                            bounds.entry(key).or_default().push(Bound {
                                rule: r,
                                on: Some(*on),
                                relation: *relation,
                                class: *class,
                                n,
                            });
                        }
                    }
                }
                Rule::One {
                    relation,
                    one_target,
                    one_source,
                    ..
                } => {
                    for (incoming, one) in [(false, *one_target), (true, *one_source)] {
                        if one {
                            maxes.entry((incoming, None)).or_default().push(Bound {
                                rule: r,
                                on: None,
                                relation: *relation,
                                class: None,
                                n: 1,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        let [entities, relations] = &self.trees;
        let mut clash = |min: &Bound, max: &Bound, t: usize| {
            let class = match (max.class, min.class) {
                (None, _) => true,
                (Some(m), Some(c)) => entities.under(c, m),
                (Some(_), None) => false,
            };
            if max.n >= min.n || !class || !relations.under(min.relation, max.relation) {
                return;
            }
            empty.clock += 1;
            for &s in entities.down(t) {
                empty.kill(entities, ENTITY, s);
            }
            if let Some(trace) = trace {
                let rules = vec![min.rule, max.rule];
                trace.add(ENTITY, entities.down(t), rules, Vec::new(), Vec::new());
            }
        };
        // The two rules meet on the lower of their types: walk up from each rule.
        let mut keys: Vec<_> = mins.keys().copied().collect();
        keys.sort_unstable();
        for (incoming, on) in keys {
            let Some(t) = on else { continue };
            let owners = entities.up(t).map(Some).chain([None]);
            for owner in owners {
                for max in maxes.get(&(incoming, owner)).into_iter().flatten() {
                    for min in &mins[&(incoming, on)] {
                        clash(min, max, t);
                    }
                }
            }
        }
        let mut keys: Vec<_> = maxes.keys().copied().collect();
        keys.sort_unstable();
        for (incoming, on) in keys {
            let Some(t) = on else { continue };
            for owner in entities.up(t).skip(1) {
                for min in mins.get(&(incoming, Some(owner))).into_iter().flatten() {
                    for max in &maxes[&(incoming, on)] {
                        debug_assert_eq!(max.on, Some(t));
                        clash(min, max, t);
                    }
                }
            }
        }
    }

    /// Types that need a relation they cannot be an end of, or whose every possible
    /// partner type is empty. Repeated until nothing changes.
    fn solve_partners(
        &self,
        active: &[usize],
        on: &[bool],
        empty: &mut Empty,
        trace: &mut Option<&mut Trace>,
    ) {
        let [entities, relations] = &self.trees;
        /// A relation that could meet a minimum: who can have it, and with whom.
        type Way = (Accepts, Accepts);
        let mut ways: HashMap<(usize, bool, Option<usize>), Vec<Way>> = HashMap::new();
        let mut needs = Vec::new();
        for &r in active {
            let Rule::Count {
                on: owner,
                relation,
                class,
                rule,
                ..
            } = &self.rules[r]
            else {
                continue;
            };
            if rule.min.unwrap_or(0) == 0 {
                continue;
            }
            let key = (*relation, rule.incoming, *class);
            ways.entry(key).or_insert_with(|| {
                let mut out: Vec<Way> = Vec::new();
                for &sub in relations.down(*relation) {
                    if empty.dead[RELATION][sub] {
                        continue;
                    }
                    let mut way = [Accepts::Any; 2];
                    if let Some(class) = class {
                        way[1] = Accepts::Under(*class);
                    }
                    for a in relations.up(sub) {
                        for &e in self.ends.get(&a).into_iter().flatten() {
                            if let Rule::End {
                                target, accepts, ..
                            } = &self.rules[e]
                            {
                                if on[e] {
                                    let side = usize::from(*target != rule.incoming);
                                    way[side] = way[side].and(entities, *accepts);
                                }
                            }
                        }
                    }
                    let way = (way[0], way[1]);
                    if way.0 != Accepts::Nothing && way.1 != Accepts::Nothing && !out.contains(&way)
                    {
                        out.push(way);
                    }
                }
                out
            });
            needs.push((r, *owner, key, 0usize));
        }
        loop {
            let mut changed = false;
            for (r, owner, key, known) in &mut needs {
                let open: Vec<Accepts> = ways[key]
                    .iter()
                    .filter(|(_, partner)| match partner {
                        Accepts::Under(p) => !empty.is_empty(entities, ENTITY, *p),
                        _ => true,
                    })
                    .map(|(own, _)| *own)
                    .collect();
                let can = |t: usize| {
                    open.iter().any(|a| match a {
                        Accepts::Any => true,
                        Accepts::Under(u) => entities.under(t, *u),
                        Accepts::Nothing => false,
                    })
                };
                if can(*owner) {
                    continue;
                }
                let stuck: Vec<usize> = entities
                    .down(*owner)
                    .iter()
                    .copied()
                    .filter(|&t| !can(t))
                    .collect();
                if stuck.len() == *known {
                    continue;
                }
                *known = stuck.len();
                empty.clock += 1;
                for &t in &stuck {
                    changed |= empty.kill(entities, ENTITY, t);
                }
                if let Some(trace) = trace {
                    let mut rules = vec![*r];
                    let mut seen = HashSet::new();
                    for &sub in relations.down(key.0) {
                        for a in relations.up(sub) {
                            if seen.insert(a) {
                                rules.extend(self.ends.get(&a).into_iter().flatten());
                            }
                        }
                    }
                    let partners = ways[key]
                        .iter()
                        .filter_map(|(_, partner)| match partner {
                            Accepts::Under(p) if empty.is_empty(entities, ENTITY, *p) => Some(*p),
                            _ => None,
                        })
                        .collect();
                    let dead_relations = relations
                        .down(key.0)
                        .iter()
                        .copied()
                        .filter(|&s| empty.dead[RELATION][s])
                        .collect();
                    trace.add(ENTITY, &stuck, rules, partners, dead_relations);
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Every rule that can have a part in `t` being empty, the ones closest to `t` first.
    fn behind(&self, trace: &Trace, kind: usize, t: usize) -> Vec<usize> {
        let mut rules = Vec::new();
        let (mut seen_rule, mut seen_cause) = (HashSet::new(), HashSet::new());
        let mut seen_type = HashSet::new();
        let mut queue = std::collections::VecDeque::from([(kind, t)]);
        while let Some((kind, t)) = queue.pop_front() {
            for &s in self.trees[kind].down(t) {
                if !seen_type.insert((kind, s)) {
                    continue;
                }
                for &c in trace.of[kind].get(&s).into_iter().flatten() {
                    if !seen_cause.insert(c) {
                        continue;
                    }
                    let cause = &trace.causes[c];
                    rules.extend(cause.rules.iter().filter(|r| seen_rule.insert(**r)));
                    queue.extend(cause.needs.iter().map(|&n| (ENTITY, n)));
                    queue.extend(cause.needs_relations.iter().map(|&n| (RELATION, n)));
                }
            }
        }
        rules
    }

    fn explain(&self) -> Contradictions {
        let all: Vec<usize> = (0..self.rules.len()).collect();
        let mut trace = Trace::default();
        let empty = self.solve(&all, Some(&mut trace));
        let mut out = Contradictions::default();
        let mut left = 0usize;

        for kind in [RELATION, ENTITY] {
            let tree = &self.trees[kind];
            let mut types: Vec<(usize, usize, usize)> = (0..tree.names.len())
                .filter(|&t| empty.is_empty(tree, kind, t))
                .map(|t| {
                    let when = match kind {
                        ENTITY => tree.down(t).iter().map(|&s| empty.when[s]).max(),
                        _ => None,
                    };
                    (when.unwrap_or(0), tree.start[t], t)
                })
                .collect();
            types.sort_unstable();
            // Rules already named for a type explain every type below it too.
            let mut named: HashMap<usize, Vec<usize>> = HashMap::new();
            for (_, _, t) in types {
                let above: HashSet<usize> = tree
                    .up(t)
                    .filter_map(|a| named.get(&a))
                    .flatten()
                    .copied()
                    .collect();
                let mut pool = self.behind(&trace, kind, t);
                pool.retain(|r| !above.contains(r));
                let holds = |rules: &[usize]| self.solve(rules, None).is_empty(tree, kind, t);
                // Sets that share no rule are separate mistakes: each is named.
                while !pool.is_empty() && holds(&pool) {
                    if out.items.len() >= MAX_EXPLAINED {
                        left += 1;
                        break;
                    }
                    let rules = shrink(&pool, &holds);
                    pool.retain(|r| !rules.contains(r));
                    // Named on the highest type these rules empty, not on each below it.
                    let alone = self.solve(&rules, None);
                    let top = tree
                        .up(t)
                        .take_while(|&a| alone.is_empty(tree, kind, a))
                        .last()
                        .unwrap_or(t);
                    self.report(&mut out, kind, top, None, &rules);
                    named.entry(top).or_default().extend(rules);
                }
            }
            left += self.explain_properties(kind, &mut out);
        }
        if left > 0 {
            out.warnings.push(format!(
                "{left} more types or properties of the schema have rules that cannot all be kept; change the ones named above first"
            ));
        }
        out
    }

    /// Optional properties no value fits. Returns how many were left unexplained.
    fn explain_properties(&self, kind: usize, out: &mut Contradictions) -> usize {
        let tree = &self.trees[kind];
        let all = vec![true; self.rules.len()];
        let mut left = 0usize;
        for (property, site) in &self.sites[kind] {
            let mut named: HashMap<usize, Vec<usize>> = HashMap::new();
            for &t in &site.types {
                if !site.rules_on.contains_key(&t) && self.trees[kind].parent[t].is_none() {
                    continue;
                }
                let (pool, def) = self.property_rules(kind, t, property, &all);
                if let Some(d) = def {
                    self.log_undecided(kind, t, property, &d.prop_type, &pool);
                }
                let mut pool = pool;
                pool.retain(|r| {
                    !tree
                        .up(t)
                        .any(|a| named.get(&a).is_some_and(|n| n.contains(r)))
                });
                // On a type below, a rule of its own can make room again.
                let below = self.sites_under(kind, t, property);
                let holds = |rules: &[usize]| {
                    let mut on = vec![false; self.rules.len()];
                    for &r in rules {
                        on[r] = true;
                    }
                    below
                        .iter()
                        .all(|&s| self.property_state(kind, s, property, &on).0)
                };
                let required = self.property_state(kind, t, property, &all).1;
                // Required: the type is empty, and reported as such.
                while !required && !pool.is_empty() && holds(&pool) {
                    if out.items.len() >= MAX_EXPLAINED {
                        left += 1;
                        break;
                    }
                    let rules = shrink(&pool, &holds);
                    pool.retain(|r| !rules.contains(r));
                    self.report(out, kind, t, Some(property), &rules);
                    named.entry(t).or_default().extend(rules);
                }
            }
        }
        left
    }

    /// Rules that may clash in a way that is not worked out here.
    fn log_undecided(&self, kind: usize, t: usize, property: &str, ty: &str, rules: &[usize]) {
        let limits: Vec<&Limit> = rules.iter().filter_map(|&r| self.limit(r)).collect();
        let patterns = limits
            .iter()
            .filter(|l| matches!(l, Limit::Pattern(_)))
            .count();
        let ranges = limits.iter().any(|l| matches!(l, Limit::Range(_)));
        let values = limits.iter().any(|l| matches!(l, Limit::Enum(_)));
        if patterns > 0 && (patterns > 1 || ranges) && !values && some_value_fits(ty, &limits) {
            debug!(
                ty = self.trees[kind].names[t],
                property,
                patterns,
                ranges,
                "schema: whether these rules leave a value is not decided"
            );
        }
    }

    fn report(
        &self,
        out: &mut Contradictions,
        kind: usize,
        t: usize,
        property: Option<&str>,
        rules: &[usize],
    ) {
        let name = self.trees[kind].names[t];
        let what = if kind == ENTITY {
            "type"
        } else {
            "relation type"
        };
        let under = match self.trees[kind].down(t).len() - 1 {
            0 => String::new(),
            1 => " and its subtype".to_string(),
            n => format!(" and its {n} subtypes"),
        };
        let claim = match property {
            Some(p) => format!("property '{p}' of {what} '{name}'{under} can hold no value"),
            None if kind == ENTITY => format!("type '{name}'{under} can have no valid entity"),
            None => format!("relation type '{name}'{under} can have no valid relation"),
        };
        let line = format!(
            "{claim}: {}; remove or change {}",
            self.sentence(rules),
            if rules.len() == 1 {
                "this rule"
            } else {
                "one of these rules"
            }
        );
        debug!("{line}");
        out.warnings.push(line);
        out.items.push(SchemaContradiction {
            type_name: name.to_string(),
            property: property.map(str::to_string),
            rules: rules.iter().map(|&r| self.as_written(r)).collect(),
        });
    }

    /// The rule as the schema writes it, to find the place to change.
    fn as_written(&self, r: usize) -> Value {
        let constraint =
            |at: usize| serde_json::to_value(&self.schema.constraints[at]).unwrap_or(Value::Null);
        let names = |kind: usize, t: usize| self.trees[kind].names[t];
        match &self.rules[r] {
            Rule::Count { at, .. }
            | Rule::One { at: Some(at), .. }
            | Rule::Property { at: Some(at), .. } => constraint(*at),
            Rule::One {
                relation, written, ..
            } => json!({"relation_type": names(RELATION, *relation), "cardinality": written}),
            Rule::End {
                relation,
                target,
                accepts,
            } => {
                let end = if *target { "target" } else { "source" };
                json!({"relation_type": names(RELATION, *relation), end: names(ENTITY, *accepts)})
            }
            Rule::Property {
                kind,
                on,
                property,
                limit,
                ..
            } => {
                let ty = if *kind == ENTITY {
                    "entity_type"
                } else {
                    "relation_type"
                };
                let (key, value) = match limit {
                    Limit::Enum(values) => ("enum_values", json!(values)),
                    _ => ("required", json!(true)),
                };
                json!({ty: names(*kind, *on), "property": property, key: value})
            }
        }
    }

    /// `RUNS needs at least 2 (constraint on Lead) but at most 1 (constraint on Person)`.
    fn sentence(&self, rules: &[usize]) -> String {
        let mut parts: Vec<String> = Vec::new();
        let mut last = String::new();
        for (i, &r) in rules.iter().enumerate() {
            let (subject, first, again) = self.phrase(r, rules);
            let place = self.place(r);
            parts.push(if i > 0 && subject == last {
                format!("{again} ({place})")
            } else {
                format!("{subject} {first} ({place})")
            });
            last = subject;
        }
        match parts.split_last() {
            Some((end, rest)) if !rest.is_empty() => format!("{} but {end}", rest.join(", ")),
            _ => parts.concat(),
        }
    }

    fn place(&self, r: usize) -> String {
        let names = |kind: usize, t: usize| self.trees[kind].names[t];
        match &self.rules[r] {
            Rule::Count { at, .. }
            | Rule::One { at: Some(at), .. }
            | Rule::Property { at: Some(at), .. } => {
                format!("constraint on {}", self.schema.constraints[*at].target)
            }
            Rule::One { relation, .. } => {
                format!("cardinality of {}", names(RELATION, *relation))
            }
            Rule::End {
                relation, target, ..
            } => format!(
                "{} of {}",
                if *target { "target" } else { "source" },
                names(RELATION, *relation)
            ),
            Rule::Property {
                kind, on, property, ..
            } => format!("property {}.{property}", names(*kind, *on)),
        }
    }

    /// The rule as `(subject, words, words when the subject was just named)`.
    fn phrase(&self, r: usize, among: &[usize]) -> (String, String, String) {
        let same = |subject: String, words: String| (subject, words.clone(), words);
        match &self.rules[r] {
            Rule::Count { rule, .. } => {
                let subject = format!(
                    "{}{}{}",
                    if rule.incoming { "incoming " } else { "" },
                    rule.relation,
                    rule.class.map(|c| format!(" ({c})")).unwrap_or_default()
                );
                // A rule with both bounds is told by the one that matters here.
                let max_matters = rule.max.filter(|max| {
                    rule.min.is_none()
                        || among.iter().any(|&o| match &self.rules[o] {
                            Rule::Count { rule: other, .. } => {
                                o != r
                                    && other.incoming == rule.incoming
                                    && other.min.is_some_and(|m| m > *max)
                            }
                            _ => false,
                        })
                });
                match max_matters {
                    Some(max) => (
                        subject,
                        format!("allows at most {max}"),
                        format!("at most {max}"),
                    ),
                    None => {
                        let min = rule.min.unwrap_or(0);
                        same(subject, format!("needs at least {min}"))
                    }
                }
            }
            Rule::One {
                relation,
                one_target,
                one_source,
                ..
            } => {
                let name = self.trees[RELATION].names[*relation];
                let end = match (one_target, one_source) {
                    (true, true) => "source and per target",
                    (true, false) => "source",
                    _ => "target",
                };
                same(name.to_string(), format!("allows at most 1 per {end}"))
            }
            Rule::End {
                relation,
                target,
                accepts,
            } => same(
                self.trees[RELATION].names[*relation].to_string(),
                format!(
                    "only {} {}",
                    if *target { "ends at" } else { "starts from" },
                    self.trees[ENTITY].names[*accepts]
                ),
            ),
            Rule::Property {
                property, limit, ..
            } => same(
                property.to_string(),
                match limit {
                    Limit::Required => "is required".to_string(),
                    Limit::Enum(values) => {
                        let shown: Vec<&str> = values.iter().take(5).map(String::as_str).collect();
                        match (shown.is_empty(), values.len() - shown.len()) {
                            (true, _) => "must be one of no values".to_string(),
                            (_, 0) => format!("must be one of {}", shown.join(", ")),
                            (_, n) => format!("must be one of {} and {n} more", shown.join(", ")),
                        }
                    }
                    Limit::Range(params) => range_words(params),
                    Limit::Pattern(re) => format!("must match /{}/", re.as_str()),
                },
            ),
        }
    }
}

impl Trace {
    fn add(
        &mut self,
        kind: usize,
        members: &[usize],
        rules: Vec<usize>,
        needs: Vec<usize>,
        needs_relations: Vec<usize>,
    ) {
        let id = self.causes.len();
        self.causes.push(Cause {
            rules,
            needs,
            needs_relations,
        });
        for &t in members {
            self.of[kind].entry(t).or_default().push(id);
        }
    }
}

/// The smallest part of `rules` for which `holds` stays true: no rule of it can be left out.
/// Rules at the end go first. Halves, quarters and so on are tried before single rules, so
/// a long list costs little when few rules matter.
fn shrink(rules: &[usize], holds: &dyn Fn(&[usize]) -> bool) -> Vec<usize> {
    let mut kept = rules.to_vec();
    let mut size = (kept.len() / 2).max(1);
    loop {
        let mut end = kept.len();
        while end > 0 {
            let from = end.saturating_sub(size);
            let mut without = kept.clone();
            without.drain(from..end);
            if holds(&without) {
                kept = without;
            }
            end = from;
        }
        if size == 1 {
            return kept;
        }
        size /= 2;
    }
}

fn text_of(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_string)
}

/// `must be at least 10 and below 20`.
fn range_words(params: &Value) -> String {
    let flag = |k: &str| params.get(k).and_then(Value::as_bool).unwrap_or(false);
    let bound = |k: &str| params.get(k).filter(|b| !b.is_null()).map(text_of);
    let parts: Vec<String> = [
        (
            "min",
            if flag("min_exclusive") {
                "be above"
            } else {
                "be at least"
            },
            "",
        ),
        (
            "max",
            if flag("max_exclusive") {
                "be below"
            } else {
                "be at most"
            },
            "",
        ),
        ("min_length", "have at least", " characters"),
        ("max_length", "have at most", " characters"),
    ]
    .into_iter()
    .filter_map(|(k, words, unit)| bound(k).map(|b| format!("{words} {b}{unit}")))
    .collect();
    format!("must {}", parts.join(" and "))
}

/// Whether some value of declared type `ty` can keep every limit. `true` whenever that is
/// not worked out. Types with a list of possible values (an enum, a boolean) are tried
/// value by value with the validator's own tests.
fn some_value_fits(ty: &str, limits: &[&Limit]) -> bool {
    let lower = ty.to_lowercase();
    let number = matches!(lower.as_str(), "integer" | "int" | "number" | "float");
    let text =
        ty.starts_with("ref:") || matches!(lower.as_str(), "string" | "text" | "date" | "datetime");
    let boolean = matches!(lower.as_str(), "boolean" | "bool");
    if !number && !text && !boolean {
        // The validator lets an array or an object through ranges and enums.
        return true;
    }
    let enums: Vec<&[String]> = limits
        .iter()
        .filter_map(|l| match l {
            Limit::Enum(v) => Some(v.as_slice()),
            _ => None,
        })
        .collect();
    let ranges: Vec<&Value> = limits
        .iter()
        .filter_map(|l| match l {
            Limit::Range(p) => Some(*p),
            _ => None,
        })
        .collect();
    let candidates: Option<Vec<Value>> = match (boolean, enums.iter().min_by_key(|e| e.len())) {
        (true, _) => Some(vec![json!(true), json!(false)]),
        (_, Some(values)) if number => Some(
            values
                .iter()
                .filter_map(|s| serde_json::from_str(s).ok())
                .collect(),
        ),
        (_, Some(values)) => Some(values.iter().map(|s| json!(s)).collect()),
        _ => None,
    };
    if let Some(candidates) = candidates {
        return candidates.iter().any(|v| {
            value_matches_type(v, ty)
                && limits.iter().all(|l| match l {
                    Limit::Required => true,
                    Limit::Enum(values) => enum_allows(values, v),
                    Limit::Range(params) => in_range(v, params),
                    Limit::Pattern(re) => re.is_match(&text_of(v)),
                })
        });
    }

    // Length bounds count characters of the value's text, whatever its type.
    let length = |k: &str| -> Vec<u64> {
        let read = |p: &&Value| p.get(k)?.as_u64();
        ranges.iter().filter_map(read).collect()
    };
    let (shortest, longest) = (length("min_length"), length("max_length"));
    if let (Some(lo), Some(hi)) = (shortest.iter().max(), longest.iter().min()) {
        if lo > hi {
            return false;
        }
    }
    // Text is compared with a number by the number it spells, with text by characters. A
    // number ignores a bound written as text.
    let integer = matches!(lower.as_str(), "integer" | "int");
    let numbers = Bounds::of(&ranges, |v| v.as_f64());
    if numbers.clash(|a, b| a.partial_cmp(b)) || (integer && numbers.no_integer()) {
        return false;
    }
    !text || !Bounds::of(&ranges, |v| v.as_str()).clash(|a, b| Some(a.cmp(b)))
}

/// The bounds of one kind that several ranges set, each with whether it is left out itself.
struct Bounds<T> {
    min: Vec<(T, bool)>,
    max: Vec<(T, bool)>,
}

impl<T: Copy> Bounds<T> {
    fn of<'v>(ranges: &[&'v Value], read: impl Fn(&'v Value) -> Option<T>) -> Self {
        let side = |bound: &str, open: &str| {
            ranges
                .iter()
                .filter_map(|p| {
                    let open = p.get(open).and_then(Value::as_bool).unwrap_or(false);
                    Some((read(p.get(bound)?)?, open))
                })
                .collect()
        };
        Self {
            min: side("min", "min_exclusive"),
            max: side("max", "max_exclusive"),
        }
    }

    /// Some lower bound is above some upper bound.
    fn clash(&self, order: impl Fn(&T, &T) -> Option<std::cmp::Ordering>) -> bool {
        use std::cmp::Ordering::{Equal, Greater};
        self.min.iter().any(|(lo, lo_open)| {
            self.max.iter().any(|(hi, hi_open)| match order(lo, hi) {
                Some(Greater) => true,
                Some(Equal) => *lo_open || *hi_open,
                _ => false,
            })
        })
    }
}

impl Bounds<f64> {
    /// No whole number lies between the bounds (`above 1 and below 2`). Bounds past 2^53
    /// are not exact as `f64` and are not judged.
    fn no_integer(&self) -> bool {
        const EXACT: f64 = 9_007_199_254_740_992.0;
        let lo = self.min.iter().map(|&(b, open)| {
            if open && b.fract() == 0.0 {
                b + 1.0
            } else {
                b.ceil()
            }
        });
        let hi = self.max.iter().map(|&(b, open)| {
            if open && b.fract() == 0.0 {
                b - 1.0
            } else {
                b.floor()
            }
        });
        let (lo, hi) = (
            lo.fold(f64::NEG_INFINITY, f64::max),
            hi.fold(f64::INFINITY, f64::min),
        );
        lo.abs() < EXACT && hi.abs() < EXACT && lo > hi
    }
}
