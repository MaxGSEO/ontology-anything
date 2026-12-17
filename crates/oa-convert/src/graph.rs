//! Facts read deterministically from a structured file (source code, a chat export, a
//! calendar, a contact card, GeoJSON, GPX): typed nodes and edges, each with the places
//! in the file that state it. The engine turns a [`Graph`] into entities and relations
//! without calling a model.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;
use serde_json::Value;

use crate::Locator;

/// One place in the source that states a fact, with the source text as the quote.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Cite {
    pub at: Locator,
    pub quote: String,
}

/// An entity: a type, a display name and properties. `key` is unique in its graph.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Node {
    pub key: String,
    pub kind: String,
    pub name: String,
    pub props: BTreeMap<String, Value>,
    pub cites: Vec<Cite>,
}

/// A relation between two node keys.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Edge {
    pub kind: String,
    pub from: String,
    pub to: String,
    pub props: BTreeMap<String, Value>,
    pub cites: Vec<Cite>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    /// Things the reader skipped (a malformed line, an unknown record).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Things worth knowing that lose nothing (a secret hidden, a time kept as written).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(skip)]
    index: HashMap<String, usize>,
    #[serde(skip)]
    edge_index: HashMap<(String, String, String), usize>,
}

/// Longest quote kept per citation, in characters.
const MAX_QUOTE: usize = 300;

fn clip(s: &str) -> String {
    clip_chars(s.trim(), MAX_QUOTE)
}

/// The first `n` characters of `s`.
pub(crate) fn clip_chars(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => s[..i].to_string(),
        None => s.to_string(),
    }
}

impl Graph {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Adds a node, or merges into the node with the same key: properties not yet set
    /// are filled and the citation is appended. Returns the key.
    pub fn node(
        &mut self,
        key: impl Into<String>,
        kind: &str,
        name: &str,
        at: &Locator,
        quote: &str,
    ) -> String {
        let key = key.into();
        let cite = Cite {
            at: at.clone(),
            quote: clip(quote),
        };
        match self.index.get(&key) {
            Some(&i) => {
                let n = &mut self.nodes[i];
                if !n.cites.contains(&cite) && n.cites.len() < 64 {
                    n.cites.push(cite);
                }
            }
            None => {
                self.index.insert(key.clone(), self.nodes.len());
                self.nodes.push(Node {
                    key: key.clone(),
                    kind: kind.to_string(),
                    name: name.trim().to_string(),
                    props: BTreeMap::new(),
                    cites: vec![cite],
                });
            }
        }
        key
    }

    /// Sets a property of an existing node unless it is already set or empty.
    pub fn prop(&mut self, key: &str, name: &str, value: impl Into<Value>) {
        let value = value.into();
        if matches!(&value, Value::String(s) if s.trim().is_empty()) || value.is_null() {
            return;
        }
        if let Some(&i) = self.index.get(key) {
            self.nodes[i].props.entry(name.to_string()).or_insert(value);
        }
    }

    pub fn has(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    pub fn get(&self, key: &str) -> Option<&Node> {
        self.index.get(key).map(|&i| &self.nodes[i])
    }

    /// Adds an edge between two existing nodes, or one more citation to the same edge.
    /// Returns its index, or `None` when an end is unknown or both ends are the same.
    pub fn edge(
        &mut self,
        kind: &str,
        from: &str,
        to: &str,
        at: &Locator,
        quote: &str,
    ) -> Option<usize> {
        if from == to || !self.has(from) || !self.has(to) {
            return None;
        }
        let cite = Cite {
            at: at.clone(),
            quote: clip(quote),
        };
        let k = (kind.to_string(), from.to_string(), to.to_string());
        if let Some(&i) = self.edge_index.get(&k) {
            let e = &mut self.edges[i];
            if !e.cites.contains(&cite) && e.cites.len() < 64 {
                e.cites.push(cite);
            }
            return Some(i);
        }
        self.edge_index.insert(k, self.edges.len());
        self.edges.push(Edge {
            kind: kind.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            props: BTreeMap::new(),
            cites: vec![cite],
        });
        Some(self.edges.len() - 1)
    }

    /// Drops the nodes whose key `gone` holds, with every edge that touches one.
    pub fn remove_nodes(&mut self, gone: impl Fn(&str) -> bool) {
        let before = self.nodes.len();
        self.nodes.retain(|n| !gone(&n.key));
        if self.nodes.len() == before {
            return;
        }
        self.edges.retain(|e| !gone(&e.from) && !gone(&e.to));
        self.index = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.key.clone(), i))
            .collect();
        self.edge_index = self
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| ((e.kind.clone(), e.from.clone(), e.to.clone()), i))
            .collect();
    }

    pub fn edge_prop(&mut self, i: usize, name: &str, value: impl Into<Value>) {
        if let Some(e) = self.edges.get_mut(i) {
            e.props.entry(name.to_string()).or_insert(value.into());
        }
    }

    pub fn warn(&mut self, msg: String) {
        tracing::warn!("{msg}");
        if self.warnings.len() < 50 {
            self.warnings.push(msg);
        }
    }

    pub fn note(&mut self, msg: String) {
        tracing::info!("{msg}");
        if self.notes.len() < 50 {
            self.notes.push(msg);
        }
    }

    /// Sets `file` on every citation that has none.
    pub fn set_file(&mut self, file: &str) {
        let cites = self
            .nodes
            .iter_mut()
            .flat_map(|n| n.cites.iter_mut())
            .chain(self.edges.iter_mut().flat_map(|e| e.cites.iter_mut()));
        for c in cites {
            if c.at.file.is_none() {
                c.at.file = Some(file.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_nodes_and_edges_by_key() {
        let mut g = Graph::default();
        let at = Locator {
            line: Some(1),
            ..Locator::default()
        };
        let a = g.node("p:a", "Person", "Ann", &at, "Ann");
        g.node("p:a", "Person", "Ann", &at, "Ann again");
        let b = g.node("p:b", "Person", "Bo", &at, "Bo");
        g.prop(&a, "email", "ann@example.com");
        g.prop(&a, "email", "other@example.com");
        assert!(g.edge("KNOWS", &a, &b, &at, "Ann knows Bo").is_some());
        assert!(g.edge("KNOWS", &a, &b, &at, "Ann knows Bo").is_some());
        assert!(g.edge("KNOWS", &a, "p:zz", &at, "x").is_none());
        assert_eq!(g.nodes.len(), 2);
        assert_eq!(g.nodes[0].cites.len(), 2);
        assert_eq!(g.nodes[0].props["email"], "ann@example.com");
        assert_eq!(g.edges.len(), 1);
    }
}
