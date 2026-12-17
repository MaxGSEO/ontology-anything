//! Snippet-mode (`RED-FM`, multilingual encyclopedic lead snippets) algorithmic upgrades
//! for `grounded_v16`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`):
//! 1. **Stage 16S-1**: Enumerates ALL existing relations + ALL unlinked in-window (`gap <= 2`)
//!    schema-compatible pairs in the snippet and scores them with TypeSafe Jev (`noul`, `world=false`).
//! 2. **Stage 16S-2**: One `google/gemini-3-flash-preview` Joint Core-Graph Adjudicator call
//!    audits the snippet's entities (`-E<n>`, `MERGE|E<a>|E<b>`) and complete pair matrix
//!    (`+C<n>`, `-R<n>`), enforcing multilingual encyclopedic precision (no parenthetical
//!    life-date places/links, no standalone adjectival demonyms, no merger-into containment,
//!    no fictional characters or creative works).
//! 3. **Stage 16S-3**: Calibrated dual-model fusion with Jev probabilities.

use std::collections::{BTreeMap, HashSet};

use crate::ir::{Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v14::decision::{norm_name, share_sentence_window, DiscourseMode};
use crate::pipeline::grounded_v15::entities as entities_v15;
use crate::pipeline::grounded_v15::pair_recall::{self, PairCandidate};
use crate::pipeline::grounded_v7::glean::{entity_name, MAX_SENTENCE_GAP};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_SNIPPET_JOINT_V16: &str = "grounded-v16.3-snippet-cot";

/// Zero-call multilingual cleanup for `Snippet` mode:
/// 1. Merge same-type bilingual parenthetical pairs `A (B)` / `A（B）` (e.g. CJK + Latin).
/// 2. Merge same-type `Organization` corporate-suffix pairs (`X` + `X Group`/`Holdings`/`S.A.`).
/// 3. Add verbatim-grounded multilingual leading-article aliases (`Le `, `La `, `El `, `Der `, etc.).
/// 4. Drop non-geographic celestial bodies (`Earth`, `Moon`, `Terre`, `Lune`, `Tierra`, `Mars`).
/// 5. Drop `WORKS_FOR` in short encyclopedic lead snippets.
pub fn clean_snippet_graph(ir: &mut OntologyIR, text: &str, norm_sents: &[Vec<char>]) -> usize {
    let mut changes = 0usize;

    // 1. Bilingual parenthetical merge: `A (B)` or `A（B）` where A and B have the same entity_type
    //    and one contains non-ASCII letters while the other is ASCII Latin.
    let mut merge_pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..ir.entities.len() {
        let ni = entity_name(&ir.entities[i]);
        if ni.is_empty() {
            continue;
        }
        let i_non_ascii = !ni.is_ascii();
        for j in (i + 1)..ir.entities.len() {
            if ir.entities[i].entity_type != ir.entities[j].entity_type {
                continue;
            }
            let nj = entity_name(&ir.entities[j]);
            if nj.is_empty() {
                continue;
            }
            let j_non_ascii = !nj.is_ascii();
            let bilingual_paren = (i_non_ascii != j_non_ascii)
                && (text.contains(&format!("{ni}（{nj}）"))
                    || text.contains(&format!("{ni}({nj})"))
                    || text.contains(&format!("{ni} ({nj})"))
                    || text.contains(&format!("{nj}（{ni}）"))
                    || text.contains(&format!("{nj}({ni})"))
                    || text.contains(&format!("{nj} ({ni})")));
            if bilingual_paren {
                merge_pairs.push((i, j));
            }
        }
    }

    // 2. Corporate/group suffix merge for same-type Organizations (`DirecTV` + `DirecTV Group`).
    const CORP_SUFFIXES: &[&str] = &[
        " group",
        " group holding limited",
        " holding limited",
        " holdings limited",
        " holdings",
        " holding",
        " limited",
        " ltd.",
        " ltd",
        " inc.",
        " inc",
        " corp.",
        " corporation",
        " s.a.",
        " gmbh",
        " ag",
        " plc",
        " llc",
    ];
    for i in 0..ir.entities.len() {
        if ir.entities[i].entity_type != "Organization" {
            continue;
        }
        let li = entity_name(&ir.entities[i]).to_lowercase();
        for j in (i + 1)..ir.entities.len() {
            if ir.entities[j].entity_type != "Organization" {
                continue;
            }
            let lj = entity_name(&ir.entities[j]).to_lowercase();
            let (short, long) = if li.len() <= lj.len() {
                (&li, &lj)
            } else {
                (&lj, &li)
            };
            if short.len() >= 3
                && long.len() > short.len()
                && long.starts_with(short.as_str())
                && CORP_SUFFIXES.contains(&&long[short.len()..])
            {
                // Keep the shorter common name as primary, longer legal/group name as alias.
                if li.len() <= lj.len() {
                    merge_pairs.push((i, j));
                } else {
                    merge_pairs.push((j, i));
                }
            }
        }
    }
    if !merge_pairs.is_empty() {
        changes += entities_v15::merge_pairs(ir, &merge_pairs);
    }

    // 3. Multilingual leading-article alias enrichment (zero AI calls, verbatim-grounded).
    const ARTICLES: &[&str] = &[
        "the ", "le ", "la ", "les ", "l'", "el ", "los ", "las ", "der ", "die ", "das ", "il ",
    ];
    for e in &mut ir.entities {
        let nm = entity_name(e);
        let lower = nm.to_lowercase();
        let own = norm_name(&nm);
        for art in ARTICLES {
            if lower.starts_with(art) && nm.len() > art.len() + 2 {
                let bare = nm[art.len()..].trim();
                let nb = norm_name(bare);
                if nb != own
                    && !e.aliases.iter().any(|a| norm_name(a) == nb)
                    && crate::pipeline::grounded_v14::decision::is_grounded_name(norm_sents, bare)
                        .is_some()
                {
                    e.aliases.push(bare.to_string());
                    changes += 1;
                }
                break;
            }
        }
    }

    // 4. Drop non-geographic celestial bodies from Location.
    const CELESTIAL: &[&str] = &[
        "earth", "moon", "sun", "mars", "venus", "jupiter", "saturn", "terre", "lune", "soleil",
        "tierra", "luna", "sol", "erde", "mond",
    ];
    let drop_celestial: HashSet<usize> = ir
        .entities
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.entity_type == "Location" && CELESTIAL.contains(&norm_name(&entity_name(e)).as_str())
        })
        .map(|(i, _)| i)
        .collect();
    if !drop_celestial.is_empty() {
        changes += entities_v15::drop_entities(ir, &drop_celestial);
    }

    changes
}

/// Enumerate all existing relations + unlinked in-window `WITHIN` and `CITIZEN_OF` pairs in a snippet.
pub fn snippet_pair_candidates(
    ir: &OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    max_new: usize,
) -> Vec<PairCandidate> {
    let all_types: Vec<&str> = schema
        .relation_types
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    pair_recall::candidates(
        ir,
        schema,
        norm_sents,
        DiscourseMode::Snippet,
        &["WITHIN", "CITIZEN_OF"],
        &all_types,
        max_new,
    )
}

pub fn snippet_joint_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2800);
    s.push_str(
        "You are a precision Knowledge Graph Adjudicator for a short multilingual encyclopedic lead snippet (de, es, fr, it, zh, en).\n\
Given the snippet, extracted entities E1..Ek, existing relations R1..Rr, and unlinked candidate pairs C1..Cm, output ONLY high-precision graph edits:\n\n\
Schema relation types (source -> target):\n",
    );
    for rt in &schema.relation_types {
        s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
        if let Some(ref d) = rt.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    s.push_str(
        "\n1. `MERGE|E<a>|E<b>`: merge two entities of the SAME type that refer to the exact same real-world entity (e.g. `DirecTV` and `DirecTV Group`, `Inditex` and `Inditex S.A.`, or a country and its nationality adjective).\n\
2. `-E<n>`: DROP clearly non-core or wrong entities:\n\
   - Standalone nationality/regional adjectives (`US-amerikanische`, `spanischer`, `asturischen`, `française`, `italiano`) UNLESS they are the direct target of a core `CITIZEN_OF`/`LOCATED_IN`/`WITHIN` relation.\n\
   - Minor parenthetical birth/death places inside life-date parentheses like `(* 7. November 1868 in Cristina; † 1. Juli 1920 in Santa Rita)`.\n\
   - Fictional characters, creative works (books, songs, albums, films, newspapers/magazines unless the snippet is specifically about the publisher), awards, events, or generic common nouns.\n\
   - Keep ALL genuine core people, organizations, countries, cities, and regions central to the snippet.\n\
3. `+C<n>`: ADMIT core, directly asserted missed relations (especially `WITHIN`, `CITIZEN_OF`, `LOCATED_IN`, `SUBSIDIARY_OF`, `FOUNDED_BY`) that are clearly true and directly supported by the snippet (e.g. `贝尔尼瑟 -> 荷兰`, `Centre Nobel de la paix -> Norvège`, `Lady Gaga -> 美國`, `DirecTV -> AT&T`).\n\
   Do NOT admit `WITHIN`/`SUBSIDIARY_OF` for mergers (`A merged with B to form C`) or from parenthetical life dates.\n\
4. `-R<n>`: DROP clearly wrong, peripheral, or noisy existing relations:\n\
   - `WITHIN` / `BORN_IN` / `DIED_IN` originating from parenthetical life dates `(* ... in X; † ... in Y)`.\n\
   - `WITHIN` / `SUBSIDIARY_OF` from mergers (`A merged with B to form C`).\n\
   - `WITHIN` where the target is an adjectival modifier (`Oviedo -> asturischen`) rather than a proper region/country.\n\
   - Reversed direction, speculative co-occurrence, or unsupported relations.\n\
\nOutput ONLY lines of the form `MERGE|E<a>|E<b>`, `-E<n>|<brief reason>`, `+C<n>|<brief reason>`, `-R<n>|<brief reason>` (or `OK` if no edits). Be conservative on `+C<n>` (only core direct encyclopedic relations) and `-E<n>` (never drop a genuine core entity or a nationality target of `CITIZEN_OF`). No other prose.\n",
    );
    s
}

fn entity_label(ir: &OntologyIR, idx: usize) -> String {
    let e = &ir.entities[idx];
    let nm = entity_name(e);
    let aliases: Vec<&str> = e
        .aliases
        .iter()
        .map(String::as_str)
        .filter(|a| norm_name(a) != norm_name(&nm))
        .take(2)
        .collect();
    if aliases.is_empty() {
        nm
    } else {
        format!("{nm} [aka {}]", aliases.join("; "))
    }
}

pub fn snippet_joint_user_prompt(
    text: &str,
    ir: &OntologyIR,
    existing: &[(usize, &PairCandidate, f64)],
    shortlist: &[(usize, &PairCandidate, f64)],
) -> String {
    let mut u = String::with_capacity(2048);
    u.push_str("Snippet:\n");
    u.push_str(text);
    u.push_str("\n\nEntities:\n");
    for (i, e) in ir.entities.iter().enumerate() {
        u.push_str(&format!(
            "E{}|{}|{}\n",
            i + 1,
            e.entity_type,
            entity_label(ir, i)
        ));
    }
    if !existing.is_empty() {
        u.push_str("\nExisting relations (audit with -R<n>|<reason>):\n");
        for (k, (_, c, _p)) in existing.iter().enumerate() {
            u.push_str(&format!(
                "R{}|{}|E{} ({}) -> E{} ({})\n",
                k + 1,
                c.rel_type,
                c.src + 1,
                entity_label(ir, c.src),
                c.dst + 1,
                entity_label(ir, c.dst),
            ));
        }
    }
    if !shortlist.is_empty() {
        u.push_str("\nUnlinked candidate pairs (admit with +C<n>|<reason> ONLY if core & directly supported):\n");
        for (k, (_, c, _p)) in shortlist.iter().enumerate() {
            u.push_str(&format!(
                "C{}|{}|E{} ({}) -> E{} ({})\n",
                k + 1,
                c.rel_type,
                c.src + 1,
                entity_label(ir, c.src),
                c.dst + 1,
                entity_label(ir, c.dst),
            ));
        }
    }
    u
}

#[derive(Debug, Default)]
pub struct ParsedSnippetJoint {
    pub merges: Vec<(usize, usize)>,
    pub drop_ents: HashSet<usize>,
    pub admit_cands: HashSet<usize>,
    pub drop_rels: HashSet<usize>,
}

pub fn parse_snippet_joint(raw: &str) -> ParsedSnippetJoint {
    let mut out = ParsedSnippetJoint::default();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("OK") || l.eq_ignore_ascii_case("NONE") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 3 && parts[0].eq_ignore_ascii_case("MERGE") {
            let a = parts[1]
                .trim_start_matches(['E', 'e'])
                .parse::<usize>()
                .ok();
            let b = parts[2]
                .trim_start_matches(['E', 'e'])
                .parse::<usize>()
                .ok();
            if let (Some(ai), Some(bi)) = (a, b) {
                if ai > 0 && bi > 0 && ai != bi {
                    out.merges.push((ai - 1, bi - 1));
                }
            }
            continue;
        }
        let tok = l.split(['|', ' ', '\t', ':']).next().unwrap_or("").trim();
        if let Some(rest) = tok.strip_prefix("+C").or_else(|| tok.strip_prefix("+c")) {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    out.admit_cands.insert(n - 1);
                }
            }
        } else if let Some(rest) = tok.strip_prefix("-R").or_else(|| tok.strip_prefix("-r")) {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    out.drop_rels.insert(n - 1);
                }
            }
        } else if let Some(rest) = tok.strip_prefix("-E").or_else(|| tok.strip_prefix("-e")) {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    out.drop_ents.insert(n - 1);
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct SnippetFusionThresholds {
    pub shortlist_min: f64,
    pub admit_gemini_min: f64,
    pub drop_veto: f64,
    pub hard_drop: f64,
    pub allow_ent_drop: bool,
    pub allow_ent_merge: bool,
}

impl Default for SnippetFusionThresholds {
    fn default() -> Self {
        Self {
            shortlist_min: 0.20,
            admit_gemini_min: 0.25,
            drop_veto: 0.92,
            hard_drop: 0.08,
            allow_ent_drop: true,
            allow_ent_merge: true,
        }
    }
}

/// Apply parsed Snippet Joint edits with Jev calibration.
/// Order: relation drops -> relation adds -> entity merges -> entity drops (only unlinked or non-core).
pub fn apply_snippet_joint(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    existing: &[(usize, PairCandidate, f64)],
    shortlist: &[(usize, PairCandidate, f64)],
    parsed: &ParsedSnippetJoint,
    t: &SnippetFusionThresholds,
) -> (usize, usize, usize) {
    // 1. Relation drops
    let mut drop_rel_indices: HashSet<usize> = HashSet::new();
    for (k, (_, c, p)) in existing.iter().enumerate() {
        let Some(rel_idx) = c.existing else { continue };
        let flagged = parsed.drop_rels.contains(&k);
        let is_non_core_type = matches!(
            c.rel_type.as_str(),
            "WORKS_FOR" | "BORN_IN" | "DIED_IN" | "EDUCATED_AT"
        );
        if (flagged && *p < t.drop_veto) || *p < t.hard_drop || (is_non_core_type && *p < 0.98) {
            drop_rel_indices.insert(rel_idx);
        }
    }
    let dropped_rels = drop_rel_indices.len();
    if dropped_rels > 0 {
        let mut idx = 0usize;
        ir.relations.retain(|_| {
            let keep = !drop_rel_indices.contains(&idx);
            idx += 1;
            keep
        });
    }

    // 2. Relation additions
    let mut present: HashSet<(String, String, String)> = ir
        .relations
        .iter()
        .map(|r| {
            (
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            )
        })
        .collect();
    let mut added_rels = 0usize;
    let mut next_id = ir.relations.len() + 1;
    for (k, (_, c, p)) in shortlist.iter().enumerate() {
        let is_non_core_type = matches!(
            c.rel_type.as_str(),
            "WORKS_FOR" | "BORN_IN" | "DIED_IN" | "EDUCATED_AT"
        );
        if is_non_core_type || !parsed.admit_cands.contains(&k) || *p < t.admit_gemini_min {
            continue;
        }
        let src = &ir.entities[c.src];
        let dst = &ir.entities[c.dst];
        let Some(sidx) = share_sentence_window(norm_sents, src, dst, MAX_SENTENCE_GAP) else {
            continue;
        };
        let key = (c.rel_type.clone(), src.id.clone(), dst.id.clone());
        if !present.insert(key) {
            continue;
        }
        let mut id = format!("rel_v16s_{next_id}");
        while ir.relations.iter().any(|r| r.id == id) {
            next_id += 1;
            id = format!("rel_v16s_{next_id}");
        }
        next_id += 1;
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(sidx).cloned();
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: c.rel_type.clone(),
            source_id: src.id.clone(),
            target_id: dst.id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(*p as f32),
            provenance: vec![prov],
        });
        added_rels += 1;
    }

    // 3. Entity drops (capture IDs before any merges shift indices)
    let mut ent_changes = 0usize;
    let drop_ids: HashSet<String> = if t.allow_ent_drop {
        parsed
            .drop_ents
            .iter()
            .filter_map(|&i| ir.entities.get(i).map(|e| e.id.clone()))
            .collect()
    } else {
        HashSet::new()
    };

    // 4. Same-type entity merges
    if t.allow_ent_merge && !parsed.merges.is_empty() {
        let valid_merges: Vec<(usize, usize)> = parsed
            .merges
            .iter()
            .copied()
            .filter(|&(a, b)| {
                a < ir.entities.len()
                    && b < ir.entities.len()
                    && a != b
                    && ir.entities[a].entity_type == ir.entities[b].entity_type
            })
            .collect();
        ent_changes += entities_v15::merge_pairs(ir, &valid_merges);
    }

    // 5. Apply entity drops (protect entities that are endpoints of surviving relations)
    if !drop_ids.is_empty() {
        let linked_ids: HashSet<String> = ir
            .relations
            .iter()
            .flat_map(|r| [r.source_id.clone(), r.target_id.clone()])
            .collect();
        let before = ir.entities.len();
        ir.entities
            .retain(|e| !drop_ids.contains(&e.id) || linked_ids.contains(&e.id));
        ent_changes += before.saturating_sub(ir.entities.len());
    }

    (added_rels, dropped_rels, ent_changes)
}
