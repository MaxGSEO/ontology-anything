use std::collections::{BTreeMap, HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

use crate::ir::{Entity, Provenance, Relation};

pub fn normalize_text(s: &str) -> String {
    s.nfc()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn normalize_key(s: &str) -> String {
    normalize_text(s).to_lowercase()
}

pub fn to_snake_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let mut prev_is_lower_or_digit = false;
    let mut prev_is_underscore = true;

    for ch in s.trim().chars() {
        if ch.is_alphanumeric() {
            if ch.is_uppercase() {
                if prev_is_lower_or_digit && !prev_is_underscore {
                    out.push('_');
                }
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
                prev_is_lower_or_digit = false;
                prev_is_underscore = false;
            } else {
                out.push(ch);
                prev_is_lower_or_digit = true;
                prev_is_underscore = false;
            }
        } else if !prev_is_underscore {
            out.push('_');
            prev_is_underscore = true;
            prev_is_lower_or_digit = false;
        }
    }

    out.trim_matches('_').to_string()
}

fn trigram_vec(s: &str) -> Vec<[char; 3]> {
    let mut chars: Vec<char> = Vec::with_capacity(s.len() + 4);
    chars.push(' ');
    chars.push(' ');
    chars.extend(s.chars());
    chars.push(' ');
    chars.push(' ');
    let mut out: Vec<[char; 3]> = chars.windows(3).map(|w| [w[0], w[1], w[2]]).collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn sorted_trigram_jaccard(a: &[[char; 3]], b: &[[char; 3]]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

pub fn trigram_jaccard(a: &str, b: &str) -> f64 {
    let ta = trigram_vec(a);
    let tb = trigram_vec(b);
    sorted_trigram_jaccard(&ta, &tb)
}

/// Lowest Jaro-Winkler score that can lead to a fuzzy merge.
const FUZZY_MIN_JW: f64 = 0.85;
/// Names shorter than this (in chars) never fuzzy-merge.
const FUZZY_MIN_CHARS: usize = 4;

/// Smallest char-multiset overlap a name of `la` chars can have with any name it
/// may fuzzy-merge with. With the full Winkler boost (4 prefix chars),
/// jw >= FUZZY_MIN_JW needs jaro >= (FUZZY_MIN_JW - 0.4) / 0.6, and
/// jaro <= (m/la + m/lb + 1) / 3 for m matched chars, so m/la + m/lb must reach
/// 3 * jaro_min - 1. The bound only rounds down, so it never drops a merge.
pub fn min_char_overlap(la: usize) -> usize {
    let jaro_min = (FUZZY_MIN_JW - 0.4) / 0.6;
    let need = 3.0 * jaro_min - 1.0 - 1e-9;
    for lb in FUZZY_MIN_CHARS..=la.saturating_mul(4).max(FUZZY_MIN_CHARS) {
        let mm = (need / (1.0 / la as f64 + 1.0 / lb as f64)).ceil().max(1.0) as usize;
        if mm <= la.min(lb) {
            return mm;
        }
    }
    1
}

/// Upper bound of `strsim::jaro_winkler(a, b)` from lengths and common prefix alone.
/// Jaro is at most (1 + lo/hi + 1) / 3 (every char of the shorter string matches,
/// no transpositions); Winkler adds 0.1 per common-prefix char (max 4).
/// Never below the real score, so filtering on it cannot drop a merge.
pub fn jaro_winkler_upper_bound(a: &str, b: &str, la: usize, lb: usize) -> f64 {
    let (lo, hi) = if la <= lb { (la, lb) } else { (lb, la) };
    if hi == 0 {
        return 1.0;
    }
    if lo == 0 {
        return 0.0;
    }
    let jaro = (2.0 + lo as f64 / hi as f64) / 3.0;
    let prefix = a
        .chars()
        .zip(b.chars())
        .take(4)
        .take_while(|(x, y)| x == y)
        .count();
    jaro + prefix as f64 * 0.1 * (1.0 - jaro)
}

pub struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    pub fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            let root = self.find(self.parent[x]);
            self.parent[x] = root;
        }
        self.parent[x]
    }

    pub fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }
}

pub fn resolve_entities_and_relations(
    mut entities: Vec<Entity>,
    relations: Vec<Relation>,
) -> (Vec<Entity>, Vec<Relation>) {
    // 1. Normalize entity properties & aliases
    for ent in &mut entities {
        ent.entity_type = normalize_text(&ent.entity_type);
        for val in ent.properties.values_mut() {
            if let serde_json::Value::String(s) = val {
                *s = normalize_text(s);
            }
        }
        ent.aliases = ent
            .aliases
            .iter()
            .map(|a| normalize_text(a))
            .filter(|a| !a.is_empty())
            .collect();
    }

    let n = entities.len();
    let mut uf = UnionFind::new(n);

    // Precompute normalized type + name per entity
    let mut type_keys: Vec<String> = Vec::with_capacity(n);
    let mut names: Vec<Option<String>> = Vec::with_capacity(n);
    for ent in &entities {
        type_keys.push(ent.entity_type.to_lowercase());
        names.push(ent.display_name().map(|s| normalize_key(&s)));
    }

    // 2. O(N) exact match + alias inverted index within same entity_type
    let mut alias_index: HashMap<(&str, String), usize> = HashMap::with_capacity(n * 2);
    for i in 0..n {
        let tk = type_keys[i].as_str();
        if let Some(ref nn) = names[i] {
            if let Some(&prev) = alias_index.get(&(tk, nn.clone())) {
                uf.union(prev, i);
            } else {
                alias_index.insert((tk, nn.clone()), i);
            }
        }
        for a in &entities[i].aliases {
            let ak = normalize_key(a);
            if let Some(&prev) = alias_index.get(&(tk, ak.clone())) {
                uf.union(prev, i);
            } else {
                alias_index.insert((tk, ak), i);
            }
        }
    }
    drop(alias_index);

    // 3. Type-blocked fuzzy similarity with lossless prefix-filter blocking.
    // Every distinct member name takes part (not only cluster roots), and no bucket
    // is capped, so the result equals the plain O(N^2) rule over all names.
    let mut by_type: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut name_seen: HashSet<(&str, &str)> = HashSet::new();
    for i in 0..n {
        if let Some(nm) = names[i].as_deref() {
            if nm.chars().count() >= FUZZY_MIN_CHARS
                && name_seen.insert((type_keys[i].as_str(), nm))
            {
                by_type.entry(type_keys[i].as_str()).or_default().push(i);
            }
        }
    }
    drop(name_seen);

    let mut fuzzy_candidates = 0usize;
    let mut fuzzy_merges = 0usize;
    for (_tk, reps) in by_type {
        let m = reps.len();
        if m < 2 {
            continue;
        }
        let strs: Vec<&str> = reps.iter().map(|&r| names[r].as_deref().unwrap()).collect();
        let char_lens: Vec<usize> = strs.iter().map(|s| s.chars().count()).collect();

        // Multiset of chars as a set of (char, occurrence) tokens; a Jaro match of m
        // chars implies a token overlap of at least m.
        let mut tok_id: HashMap<(char, u32), u32> = HashMap::new();
        let mut tok_freq: Vec<u32> = Vec::new();
        let mut toks: Vec<Vec<u32>> = Vec::with_capacity(m);
        let mut occ: HashMap<char, u32> = HashMap::new();
        for s in &strs {
            occ.clear();
            let mut v: Vec<u32> = s
                .chars()
                .map(|c| {
                    let k = occ.entry(c).or_insert(0);
                    *k += 1;
                    let next = tok_id.len() as u32;
                    let id = *tok_id.entry((c, *k)).or_insert(next);
                    if id as usize == tok_freq.len() {
                        tok_freq.push(0);
                    }
                    tok_freq[id as usize] += 1;
                    id
                })
                .collect();
            v.sort_unstable();
            toks.push(v);
        }
        drop(tok_id);
        // Global order: rarest token first.
        let mut order: Vec<u32> = (0..tok_freq.len() as u32).collect();
        order.sort_unstable_by_key(|&t| (tok_freq[t as usize], t));
        let mut rank = vec![0u32; order.len()];
        for (r, &t) in order.iter().enumerate() {
            rank[t as usize] = r as u32;
        }
        drop(order);

        // Prefix filter: two names with overlap >= t share a token among their
        // first (len - t + 1) tokens in the global order.
        let mut postings: Vec<Vec<u32>> = vec![Vec::new(); tok_freq.len()];
        let mut prefixes: Vec<Vec<u32>> = Vec::with_capacity(m);
        for (li, v) in toks.iter_mut().enumerate() {
            for t in v.iter_mut() {
                *t = rank[*t as usize];
            }
            v.sort_unstable();
            let p = (char_lens[li] + 1).saturating_sub(min_char_overlap(char_lens[li]));
            let pre: Vec<u32> = v[..p.min(v.len())].to_vec();
            for &t in &pre {
                postings[t as usize].push(li as u32);
            }
            prefixes.push(pre);
        }
        drop(toks);

        let mut stamp = vec![u32::MAX; m];
        let mut candidates: Vec<usize> = Vec::new();
        for a in 0..m {
            candidates.clear();
            for &t in &prefixes[a] {
                let post = &postings[t as usize];
                let start = post.partition_point(|&b| b as usize <= a);
                for &b in &post[start..] {
                    if stamp[b as usize] != a as u32 {
                        stamp[b as usize] = a as u32;
                        candidates.push(b as usize);
                    }
                }
            }
            fuzzy_candidates += candidates.len();
            let (na, la) = (strs[a], char_lens[a]);
            for &b in &candidates {
                let (ra, rb) = (reps[a], reps[b]);
                if uf.find(ra) == uf.find(rb) {
                    continue;
                }
                let nb = strs[b];
                // Lossless pre-filter: skip only when even the best-case Jaro-Winkler
                // score for these lengths and shared prefix cannot reach the merge bar.
                if jaro_winkler_upper_bound(na, nb, la, char_lens[b]) < FUZZY_MIN_JW {
                    continue;
                }
                let jw = strsim::jaro_winkler(na, nb);
                if jw >= 0.90 || (jw >= FUZZY_MIN_JW && trigram_jaccard(na, nb) >= 0.60) {
                    uf.union(ra, rb);
                    fuzzy_merges += 1;
                }
            }
        }
    }
    tracing::debug!(
        entities = n,
        fuzzy_candidates,
        fuzzy_merges,
        "resolver fuzzy blocking finished"
    );

    // 4. Group components and build canonical entities
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let root = uf.find(i);
        groups.entry(root).or_default().push(i);
    }

    let mut canonical_entities = Vec::with_capacity(groups.len());
    let mut id_remap: HashMap<String, String> = HashMap::new();

    for (idx, (_root, members)) in groups.into_iter().enumerate() {
        let canonical_id = format!("ent_{}", idx + 1);
        let first = &entities[members[0]];
        let entity_type = first.entity_type.clone();
        let mut merged_props = BTreeMap::new();
        let mut merged_aliases: Vec<String> = Vec::new();
        let mut alias_seen: HashSet<String> = HashSet::new();
        let mut merged_prov: Vec<Provenance> = Vec::new();

        for &m in &members {
            let e = &entities[m];
            id_remap.insert(e.id.clone(), canonical_id.clone());

            for (k, v) in &e.properties {
                if !v.is_null() {
                    merged_props.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            for a in &e.aliases {
                let key = normalize_key(a);
                if alias_seen.insert(key) {
                    merged_aliases.push(a.clone());
                }
            }
            if let Some(dn) = e.display_name() {
                let primary = merged_props
                    .get("name")
                    .or_else(|| merged_props.get("title"))
                    .and_then(|v| v.as_str())
                    .map(normalize_key);
                let dn_key = normalize_key(&dn);
                if primary.as_deref() != Some(dn_key.as_str()) && alias_seen.insert(dn_key) {
                    merged_aliases.push(dn);
                }
            }
            for p in &e.provenance {
                if !merged_prov.contains(p) {
                    merged_prov.push(p.clone());
                }
            }
        }

        canonical_entities.push(Entity {
            typed_by_source: members.iter().any(|&m| entities[m].typed_by_source),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: canonical_id,
            entity_type,
            properties: merged_props,
            aliases: merged_aliases,
            provenance: merged_prov,
            confidence: None,
        });
    }

    // 5. Remap and deduplicate relations
    let mut rel_index: HashMap<(String, String, String), usize> = HashMap::new();
    let mut canonical_relations: Vec<Relation> = Vec::new();

    for rel in relations {
        let src = id_remap
            .get(&rel.source_id)
            .cloned()
            .unwrap_or(rel.source_id);
        let dst = id_remap
            .get(&rel.target_id)
            .cloned()
            .unwrap_or(rel.target_id);
        let rel_type = normalize_text(&rel.relation_type);
        let key = (rel_type.to_lowercase(), src.clone(), dst.clone());

        if let Some(&existing_idx) = rel_index.get(&key) {
            let existing = &mut canonical_relations[existing_idx];
            for (k, v) in rel.properties {
                if !v.is_null() {
                    existing.properties.entry(k).or_insert(v);
                }
            }
            for p in rel.provenance {
                if !existing.provenance.contains(&p) {
                    existing.provenance.push(p);
                }
            }
        } else {
            let new_idx = canonical_relations.len();
            rel_index.insert(key, new_idx);
            canonical_relations.push(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: format!("rel_{}", new_idx + 1),
                relation_type: rel_type,
                source_id: src,
                target_id: dst,
                properties: rel.properties,
                provenance: rel.provenance,
                confidence: None,
            });
        }
    }

    (canonical_entities, canonical_relations)
}
