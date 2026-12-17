//! Counterexample regressions for the blocked fuzzy resolver (OA-19 -> OA-20).
//! Fuzzy blocking must be lossless: every member name takes part, and no pair the
//! plain O(N^2) rule merges may be dropped by trigram/prefix blocking or bucket caps.

use std::collections::{BTreeMap, BTreeSet};

use ontology_engine::ir::Entity;
use ontology_engine::pipeline::resolver::{
    normalize_key, resolve_entities_and_relations, trigram_jaccard, UnionFind,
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

#[test]
fn adv_alias_merged_member_name_still_participates_in_fuzzy_merge() {
    // "International Business Machines" joins the "IBM" cluster by alias; the root's
    // own name is too short for fuzzy matching, but the member name must still match.
    let ents = vec![
        ent(
            "a",
            "Organization",
            "IBM",
            &["International Business Machines"],
        ),
        ent("b", "Organization", "International Business Machines", &[]),
        ent("c", "Organization", "International Business Machine", &[]),
    ];
    let (out, _) = resolve_entities_and_relations(ents, vec![]);
    assert_eq!(
        out.len(),
        1,
        "non-root member name was dropped before fuzzy resolution; got {} entities: {:?}",
        out.len(),
        names_of(&out)
    );
}

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

fn word(state: &mut u64, len: usize, alphabet: &[u8]) -> String {
    (0..len)
        .map(|_| alphabet[(lcg(state) % alphabet.len() as u64) as usize] as char)
        .collect()
}

#[test]
fn adv_google_vs_google_inc_merges_even_in_large_prefix_bucket() {
    let mut ents = vec![
        ent("g1", "Organization", "Google", &[]),
        ent("g2", "Organization", "Google Inc.", &[]),
    ];
    // >256 entities share the "go" prefix and every trigram of "google".
    let mut st = 7u64;
    for i in 0..400 {
        let tail = word(&mut st, 8, b"bcdfhjkmpqrstvwxyz0123456789");
        ents.push(ent(
            &format!("f{i}"),
            "Organization",
            &format!("goog{tail}ogle"),
            &[],
        ));
    }
    let (out, _) = resolve_entities_and_relations(ents, vec![]);
    let groups: Vec<(Option<String>, Vec<String>)> = out
        .iter()
        .filter(|e| {
            let mut keys: Vec<String> = e.aliases.iter().map(|a| normalize_key(a)).collect();
            keys.extend(e.display_name().map(|n| normalize_key(&n)));
            keys.iter().any(|k| k == "google" || k == "google inc.")
        })
        .map(|e| (e.display_name(), e.aliases.clone()))
        .collect();
    assert_eq!(
        groups.len(),
        1,
        "\"Google\" and \"Google Inc.\" failed to merge when >256 entities share prefix/trigrams; split into {} groups: {:?}",
        groups.len(),
        groups
    );
}

#[test]
fn adv_transposed_pair_above_jw_threshold_still_merges() {
    let (a, b) = ("0123456789abcd", "1023546798abdc");
    let jw = strsim::jaro_winkler(a, b);
    assert!(jw >= 0.90, "jw={jw}");
    assert_eq!(trigram_jaccard(a, b), 0.0, "pair shares no trigram");
    let ents = vec![ent("a", "Thing", a, &[]), ent("b", "Thing", b, &[])];
    let (out, _) = resolve_entities_and_relations(ents, vec![]);
    assert_eq!(
        out.len(),
        1,
        "pair with jw={jw:.4} >= 0.90 was missed by trigram+prefix blocking: {:?}",
        names_of(&out)
    );
}

/// Plain O(N^2) reference over every member name (exact names, aliases, fuzzy rule).
fn reference_partition(ents: &[Entity]) -> BTreeSet<BTreeSet<String>> {
    let n = ents.len();
    let keys: Vec<String> = ents
        .iter()
        .map(|e| normalize_key(&e.display_name().unwrap()))
        .collect();
    let mut uf = UnionFind::new(n);
    for i in 0..n {
        for j in (i + 1)..n {
            let ai: Vec<String> = ents[i].aliases.iter().map(|a| normalize_key(a)).collect();
            let aj: Vec<String> = ents[j].aliases.iter().map(|a| normalize_key(a)).collect();
            let si: BTreeSet<&String> = ai.iter().chain(std::iter::once(&keys[i])).collect();
            let sj: BTreeSet<&String> = aj.iter().chain(std::iter::once(&keys[j])).collect();
            if si.intersection(&sj).next().is_some() {
                uf.union(i, j);
                continue;
            }
            if keys[i].chars().count() < 4 || keys[j].chars().count() < 4 {
                continue;
            }
            let jw = strsim::jaro_winkler(&keys[i], &keys[j]);
            if jw >= 0.90 || (jw >= 0.85 && trigram_jaccard(&keys[i], &keys[j]) >= 0.60) {
                uf.union(i, j);
            }
        }
    }
    let mut groups: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for (i, ent) in ents.iter().enumerate() {
        let r = uf.find(i);
        groups.entry(r).or_default().insert(ent.id.clone());
    }
    groups.into_values().collect()
}

#[test]
fn adv_random_names_match_quadratic_reference() {
    let mut st = 42u64;
    for round in 0..6 {
        let alphabet: &[u8] = if round % 2 == 0 {
            b"abcde"
        } else {
            b"abcdefghij0123"
        };
        let mut ents = Vec::new();
        let mut bases = Vec::new();
        for i in 0..150 {
            let name = if !bases.is_empty() && lcg(&mut st).is_multiple_of(2) {
                // Mutate an earlier name: swap neighbours, drop or append a char.
                let base: &String = &bases[(lcg(&mut st) % bases.len() as u64) as usize];
                let mut c: Vec<char> = base.chars().collect();
                match lcg(&mut st) % 3 {
                    0 if c.len() > 2 => {
                        let k = (lcg(&mut st) as usize) % (c.len() - 1);
                        c.swap(k, k + 1);
                    }
                    1 if c.len() > 4 => {
                        c.remove((lcg(&mut st) as usize) % c.len());
                    }
                    _ => c.push(alphabet[(lcg(&mut st) % alphabet.len() as u64) as usize] as char),
                }
                c.into_iter().collect()
            } else {
                let len = 3 + (lcg(&mut st) % 12) as usize;
                word(&mut st, len, alphabet)
            };
            bases.push(name.clone());
            let alias = if lcg(&mut st).is_multiple_of(5) {
                vec![bases[(lcg(&mut st) % bases.len() as u64) as usize].clone()]
            } else {
                vec![]
            };
            let alias_refs: Vec<&str> = alias.iter().map(|s| s.as_str()).collect();
            ents.push(ent(&format!("e{i}"), "Thing", &name, &alias_refs));
        }

        let expected = reference_partition(&ents);
        let ids_by_name: Vec<(String, String)> = ents
            .iter()
            .map(|e| (e.id.clone(), normalize_key(&e.display_name().unwrap())))
            .collect();
        let (out, _) = resolve_entities_and_relations(ents.clone(), vec![]);
        assert_eq!(
            out.len(),
            expected.len(),
            "round {round}: group count differs"
        );
        // Every reference group's names must land in a single output entity.
        for g in &expected {
            let names: BTreeSet<&String> = ids_by_name
                .iter()
                .filter(|(id, _)| g.contains(id))
                .map(|(_, n)| n)
                .collect();
            let holders = out
                .iter()
                .filter(|e| {
                    let mut ks: BTreeSet<String> =
                        e.aliases.iter().map(|a| normalize_key(a)).collect();
                    ks.extend(e.display_name().map(|n| normalize_key(&n)));
                    names.iter().any(|n| ks.contains(*n))
                })
                .count();
            assert!(holders >= 1, "round {round}: group {g:?} missing");
        }
    }
}
