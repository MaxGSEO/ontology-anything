//! Counterexample regressions for the blocked fuzzy resolver (OA-18 -> OA-19).
//! The indexed resolver must merge exactly what the plain O(N^2) rule merges.

use std::collections::{BTreeMap, BTreeSet};

use ontology_engine::ir::Entity;
use ontology_engine::pipeline::resolver::{
    jaro_winkler_upper_bound, normalize_key, resolve_entities_and_relations, trigram_jaccard,
    UnionFind,
};
use serde_json::Value;

fn ent(id: &str, ty: &str, name: &str, aliases: &[&str]) -> Entity {
    let mut props = BTreeMap::new();
    props.insert("name".to_string(), Value::String(name.to_string()));
    Entity {
        typed_by_source: false,
        lineage: Default::default(),
        status: None,
        retracted_reason: None,
        id: id.to_string(),
        entity_type: ty.to_string(),
        properties: props,
        aliases: aliases.iter().map(|s| s.to_string()).collect(),
        provenance: vec![],
        confidence: None,
    }
}

fn names_of(ents: &[Entity]) -> Vec<Option<String>> {
    ents.iter().map(|e| e.display_name()).collect()
}

fn merged_count(pairs: &[(&str, &str)]) -> usize {
    let ents = pairs
        .iter()
        .enumerate()
        .map(|(i, (ty, n))| ent(&format!("e{i}"), ty, n, &[]))
        .collect();
    resolve_entities_and_relations(ents, vec![]).0.len()
}

#[test]
fn adv_alias_chain_still_merges() {
    let ents = vec![
        ent("a", "Person", "Kim Minsu", &["Minsu K."]),
        ent("b", "Person", "Minsu K.", &["김민수"]),
        ent("c", "Person", "김민수", &[]),
    ];
    let (out, _) = resolve_entities_and_relations(ents, vec![]);
    assert_eq!(out.len(), 1, "alias chain split: {:?}", names_of(&out));
}

#[test]
fn adv_same_name_different_type_stays_apart() {
    assert_eq!(
        merged_count(&[("Person", "Jordan"), ("Country", "Jordan")]),
        2
    );
}

#[test]
fn adv_trigram_jaccard_edges() {
    assert_eq!(trigram_jaccard("", ""), 1.0);
    assert_eq!(trigram_jaccard("google", "google"), 1.0);
}

#[test]
fn adv_fuzzy_short_vs_suffixed_name_still_merges() {
    let jw = strsim::jaro_winkler("google", "google inc.");
    assert!(jw >= 0.90, "jw={jw}");
    let ents = vec![
        ent("a", "Organization", "Google", &[]),
        ent("b", "Organization", "Google Inc.", &[]),
    ];
    let (out, _) = resolve_entities_and_relations(ents, vec![]);
    assert_eq!(
        out.len(),
        1,
        "fuzzy duplicate no longer merged: {:?}",
        names_of(&out)
    );
}

#[test]
fn adv_more_suffixed_company_pairs_merge() {
    for (a, b) in [
        ("Microsoft", "Microsoft Corp."),
        ("Samsung", "Samsung Electronics"),
        ("Naver", "Naver Corp."),
        ("Kakao", "Kakao Corp"),
        ("Toss", "Toss Inc."),
    ] {
        let (ka, kb) = (normalize_key(a), normalize_key(b));
        let jw = strsim::jaro_winkler(&ka, &kb);
        let rule = jw >= 0.90 || (jw >= 0.85 && trigram_jaccard(&ka, &kb) >= 0.60);
        let got = merged_count(&[("Organization", a), ("Organization", b)]);
        // The resolver must follow the merge rule exactly; no pre-filter may veto it.
        assert_eq!(got, if rule { 1 } else { 2 }, "{a} vs {b}: jw={jw}");
    }
}

#[test]
fn adv_upper_bound_never_below_real_score() {
    let words = [
        "google",
        "google inc.",
        "goog",
        "microsoft",
        "microsoft corp.",
        "kim minsu",
        "minsu k.",
        "김민수",
        "김민수 대표",
        "samsung electronics",
        "samsung",
        "a",
        "",
        "abcd",
        "dcba",
        "ontology engine",
        "ontology",
        "jordan",
        "jordan river",
    ];
    for a in words {
        for b in words {
            let real = strsim::jaro_winkler(a, b);
            let ub = jaro_winkler_upper_bound(a, b, a.chars().count(), b.chars().count());
            assert!(
                ub + 1e-12 >= real,
                "{a:?} vs {b:?}: bound {ub} < real {real}"
            );
        }
    }
}

/// Plain O(N^2) reference of the merge rule (pre-OA-18 behavior), names only.
fn reference_partition(names: &[String]) -> BTreeSet<BTreeSet<usize>> {
    let keys: Vec<String> = names.iter().map(|n| normalize_key(n)).collect();
    let n = keys.len();
    let mut uf = UnionFind::new(n);
    for i in 0..n {
        for j in (i + 1)..n {
            if keys[i] == keys[j] {
                uf.union(i, j);
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if keys[i].chars().count() < 4 || keys[j].chars().count() < 4 {
                continue;
            }
            let jw = strsim::jaro_winkler(&keys[i], &keys[j]);
            if jw >= 0.90 || (jw >= 0.85 && trigram_jaccard(&keys[i], &keys[j]) >= 0.60) {
                uf.union(i, j);
            }
        }
    }
    let mut groups: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for i in 0..n {
        let r = uf.find(i);
        groups.entry(r).or_default().insert(i);
    }
    groups.into_values().collect()
}

#[test]
fn adv_indexed_resolver_matches_quadratic_reference() {
    let bases = [
        "Google",
        "Microsoft",
        "Samsung",
        "Naver",
        "Kakao",
        "Toss",
        "Anthropic",
        "OpenAI",
        "Ontology Engine",
        "Preconquer",
        "Hyundai Motor",
        "LG Energy",
        "SK Hynix",
        "Coupang",
        "Line",
        "Daangn",
        "Krafton",
        "Nexon",
    ];
    let suffixes = [
        "",
        " Inc.",
        " Corp.",
        " Co., Ltd.",
        " Holdings",
        " Korea",
        " Group",
    ];
    let mut names = Vec::new();
    for b in bases {
        for s in suffixes {
            names.push(format!("{b}{s}"));
        }
        names.push(b.to_lowercase());
        names.push(b.to_uppercase());
    }

    let ents: Vec<Entity> = names
        .iter()
        .enumerate()
        .map(|(i, n)| ent(&format!("e{i}"), "Organization", n, &[]))
        .collect();
    let (out, _) = resolve_entities_and_relations(ents, vec![]);

    // Map resolver output back to input indices through the aliases + name.
    let mut got: BTreeSet<BTreeSet<usize>> = BTreeSet::new();
    let mut seen = 0usize;
    for e in &out {
        let mut keys: BTreeSet<String> = e.aliases.iter().map(|a| normalize_key(a)).collect();
        if let Some(n) = e.display_name() {
            keys.insert(normalize_key(&n));
        }
        let members: BTreeSet<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, n)| keys.contains(&normalize_key(n)))
            .map(|(i, _)| i)
            .collect();
        seen += members.len();
        got.insert(members);
    }
    assert_eq!(
        seen,
        names.len(),
        "every input must land in exactly one entity"
    );
    assert_eq!(got, reference_partition(&names));
}
