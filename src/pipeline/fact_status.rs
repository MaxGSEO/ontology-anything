//! Fact status: whether an extracted fact still holds.
//!
//! A fact is `superseded` when the source corrects, amends or replaces it (the older
//! value), and `retracted` when the source withdraws, cancels or voids it (with the
//! reason quoted). A fact with no status is current. Statuses come from two places:
//!
//! 1. The extraction model marks them (`"status"`, `"retracted_reason"`) when the source
//!    has correction or withdrawal words ([`asks_for_status`] adds [`PROMPT_RULE`] to the
//!    prompt only then). A mark is kept only when the fact's quote or sentence states a
//!    correction or withdrawal ([`accept`]); otherwise it is dropped and logged.
//! 2. Deterministically ([`settle`], run on every strategy's result): of two relations in
//!    one cardinality slot, or two versions of one entity, the one whose `valid_until`
//!    ends at or before the other's `valid_from` is superseded.
//!
//! auto-ontology-mcp keeps both kinds as history (`_status`, `status`), and
//! `run_sql(current=true)` or `_status NOT IN ('superseded','retracted')` reads only the
//! current facts.

use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::{debug, info};

use crate::ir::{Entity, FactStatus, OntologyIR, Relation};
use crate::schema::{OntologySchema, PropertyDef};
use crate::serializer::auto_ontology_mcp::normalize_temporal;

/// Words that say a value was corrected, amended or replaced (lowercase, whole words).
const CORRECTION_WORDS: &[&str] = &[
    "corrected",
    "correction",
    "corrections",
    "corrects",
    "correcting",
    "amend",
    "amended",
    "amends",
    "amendment",
    "revised",
    "revises",
    "revision",
    "replace",
    "replaced",
    "replaces",
    "supersede",
    "superseded",
    "supersedes",
    "restated",
    "erratum",
    "errata",
    "updated",
    "previously",
];
const CORRECTION_PHRASES: &[&str] = &[
    "instead of",
    "changed to",
    "should read",
    "should have been",
    "was wrong",
    "in error",
];
/// Korean correction stems (substring match): 정정, 수정, 변경, 대체, 갱신, 오기, 바로잡-.
const CORRECTION_KO: &[&str] = &["정정", "수정", "변경", "대체", "갱신", "오기", "바로잡"];

/// Words that say a fact was withdrawn, cancelled or voided.
const WITHDRAWAL_WORDS: &[&str] = &[
    "withdraw",
    "withdrawn",
    "withdraws",
    "withdrew",
    "withdrawal",
    "retract",
    "retracted",
    "retracts",
    "retraction",
    "cancel",
    "canceled",
    "cancelled",
    "cancels",
    "cancellation",
    "void",
    "voided",
    "voids",
    "revoke",
    "revoked",
    "revokes",
    "revocation",
    "rescind",
    "rescinded",
    "rescinds",
    "annul",
    "annulled",
    "annuls",
    "annulment",
    "invalidated",
    "nullified",
    "disregard",
];
const WITHDRAWAL_PHRASES: &[&str] = &["no longer valid", "struck out", "struck from"];
/// Korean withdrawal stems: 취소, 철회, 무효, 번복, 파기.
const WITHDRAWAL_KO: &[&str] = &["취소", "철회", "무효", "번복", "파기"];

/// The words that put [`PROMPT_RULE`] into the prompt: the strong forms of the two lists
/// above, so a document that only says "updated" or "previously" keeps the plain prompt.
const PROMPT_WORDS: &[&str] = &[
    "corrected",
    "correction",
    "corrections",
    "corrects",
    "amended",
    "amends",
    "amendment",
    "erratum",
    "errata",
    "supersede",
    "superseded",
    "supersedes",
    "withdraw",
    "withdrawn",
    "withdraws",
    "withdrew",
    "retract",
    "retracted",
    "retracts",
    "retraction",
    "canceled",
    "cancelled",
    "cancels",
    "cancellation",
    "voided",
    "revoked",
    "rescinded",
    "annulled",
];
const PROMPT_KO: &[&str] = &["정정", "취소", "철회", "무효", "번복"];

/// The prompt rule that asks the model to mark corrected and withdrawn facts.
pub const PROMPT_RULE: &str =
    "- When the source corrects, amends or replaces a value, output the old \
    value too, as its own entity or relation with its own evidence, and add \
    \"status\":\"superseded\" to that object (not to its properties). When the source \
    withdraws, cancels or voids a fact, add \"status\":\"retracted\" and \
    \"retracted_reason\": the source's words for why, quoted. The value that holds now has \
    no status. Never mark a fact the source does not correct or withdraw.\n";

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn has_cue(text: &str, words_list: &[&str], phrases: &[&str], ko: &[&str]) -> bool {
    if ko.iter().any(|k| text.contains(k)) {
        return true;
    }
    let ws = words(text);
    if ws.iter().any(|w| words_list.contains(&w.as_str())) {
        return true;
    }
    let joined = format!(" {} ", ws.join(" "));
    phrases.iter().any(|p| joined.contains(&format!(" {p} ")))
}

/// True when `text` says a value was corrected, amended or replaced.
pub fn has_correction_cue(text: &str) -> bool {
    has_cue(text, CORRECTION_WORDS, CORRECTION_PHRASES, CORRECTION_KO)
}

/// True when `text` says a fact was withdrawn, cancelled or voided.
pub fn has_withdrawal_cue(text: &str) -> bool {
    has_cue(text, WITHDRAWAL_WORDS, WITHDRAWAL_PHRASES, WITHDRAWAL_KO)
}

/// True when the source has a strong correction or withdrawal word, so the extraction
/// prompt asks for statuses ([`PROMPT_RULE`]).
pub fn asks_for_status(source: &str) -> bool {
    has_cue(source, PROMPT_WORDS, &[], PROMPT_KO)
}

/// A status as the model or a file spells it (`superseded`, `Withdrawn`, `정정 전`,
/// `취소됨`); `None` for a current fact (`current`, `corrected`, `new`) or an unknown word.
pub fn parse(raw: &str) -> Option<FactStatus> {
    let t = raw.trim().to_lowercase();
    let folded: String = t.chars().filter(|c| c.is_alphanumeric()).collect();
    match folded.as_str() {
        "superseded" | "supersede" | "replaced" | "outdated" | "obsolete" | "old" | "previous"
        | "former" | "prior" | "overridden" | "overwritten" => return Some(FactStatus::Superseded),
        "retracted" | "retract" | "withdrawn" | "withdraw" | "cancelled" | "canceled"
        | "cancel" | "voided" | "void" | "revoked" | "rescinded" | "annulled" | "invalidated"
        | "invalid" => return Some(FactStatus::Retracted),
        _ => {}
    }
    if ["취소", "철회", "무효", "번복", "파기"]
        .iter()
        .any(|k| t.contains(k))
    {
        return Some(FactStatus::Retracted);
    }
    if ["정정", "변경 전", "변경전", "이전", "대체됨", "구 "]
        .iter()
        .any(|k| t.contains(k))
    {
        return Some(FactStatus::Superseded);
    }
    None
}

/// Keys a model may use for the status and the reason.
const STATUS_KEYS: [&str; 3] = ["status", "fact_status", "_status"];
const REASON_KEYS: [&str; 3] = ["retracted_reason", "retraction_reason", "_retracted_reason"];

/// The status and reason a model reply claims for one fact: from the object itself, or
/// from its `properties` when the schema declares no property of that name (a declared
/// `status`, such as an order's `cancelled`, is data and stays). Taken claims leave
/// `props`.
pub fn take_claim(
    obj: &Value,
    props: &mut Map<String, Value>,
    declared: Option<&BTreeMap<String, PropertyDef>>,
) -> (Option<FactStatus>, Option<String>) {
    let declares = |k: &str| declared.is_some_and(|d| d.contains_key(k));
    let text = |v: &Value| {
        v.as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let mut status = STATUS_KEYS
        .iter()
        .find_map(|k| obj.get(*k).and_then(text))
        .and_then(|s| parse(&s));
    if status.is_none() {
        for k in STATUS_KEYS {
            if declares(k) {
                continue;
            }
            if let Some(s) = props.get(k).and_then(text).and_then(|s| parse(&s)) {
                status = Some(s);
                props.remove(k);
                break;
            }
        }
    }
    let mut reason = REASON_KEYS.iter().find_map(|k| obj.get(*k).and_then(text));
    for k in REASON_KEYS {
        if declares(k) {
            continue;
        }
        if let Some(r) = props.remove(k) {
            reason = reason.or_else(|| text(&r));
        }
    }
    (status, reason)
}

/// What a claimed status becomes once checked against its evidence: `contexts` are the
/// fact's quote and the sentences around it, `reason_quote` the claimed reason as it
/// stands in the source (when it does). A `retracted` claim needs a withdrawal word (with
/// only a correction word it is `superseded`); a `superseded` claim needs either. The
/// reason is the source's own words: the located reason, else the first context with a
/// withdrawal word.
pub fn accept(
    claim: Option<FactStatus>,
    contexts: &[&str],
    reason_quote: Option<&str>,
) -> (Option<FactStatus>, Option<String>) {
    let Some(claim) = claim else {
        return (None, None);
    };
    let mut all: Vec<&str> = contexts.to_vec();
    all.extend(reason_quote);
    let withdrawn = all.iter().any(|c| has_withdrawal_cue(c));
    let corrected = all.iter().any(|c| has_correction_cue(c));
    let status = match claim {
        FactStatus::Retracted if withdrawn => Some(FactStatus::Retracted),
        FactStatus::Retracted | FactStatus::Superseded if corrected || withdrawn => {
            Some(FactStatus::Superseded)
        }
        _ => None,
    };
    if status.is_none() {
        debug!(
            claim = claim.as_str(),
            "fact status claimed without a correction or withdrawal in its evidence; dropped"
        );
    }
    let reason = (status == Some(FactStatus::Retracted))
        .then(|| {
            reason_quote.map(str::to_string).or_else(|| {
                contexts
                    .iter()
                    .find(|c| has_withdrawal_cue(c))
                    .map(|c| c.trim().to_string())
            })
        })
        .flatten();
    (status, reason)
}

/// The sentence of `text` around chars `start..end` (`.`, `!`, `?`, `。` or a line break
/// end one), and the one after it, where a correction is often stated.
pub fn sentence_around(text: &str, start: usize, end: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let stop = |c: char| matches!(c, '.' | '!' | '?' | '。' | '\n');
    let end = end.min(chars.len());
    let mut s = start.min(end);
    while s > 0 && !stop(chars[s - 1]) {
        s -= 1;
    }
    let mut e = end;
    let mut sentences = 0;
    while e < chars.len() {
        if stop(chars[e]) {
            sentences += 1;
            if sentences == 2 {
                e += 1;
                break;
            }
        }
        e += 1;
    }
    chars[s..e].iter().collect::<String>().trim().to_string()
}

/// True when `a` ended at or before `b` started: `a.valid_until <= b.valid_from`, compared
/// at the coarser of the two precisions (`2019` ends before `2020`, `2020` before `2020`).
fn ended_before(a: &BTreeMap<String, Value>, b: &BTreeMap<String, Value>) -> bool {
    let (Some(until), Some(from)) = (
        a.get("valid_until").and_then(normalize_temporal),
        b.get("valid_from").and_then(normalize_temporal),
    ) else {
        return false;
    };
    let n = until.len().min(from.len()).min(10);
    until[..n] <= from[..n]
}

/// Marks superseded every relation that ended where another relation of its cardinality
/// slot starts: the same type from the same source (a `many_to_one` or unstated
/// cardinality), to the same target (`one_to_many`), or between the same two entities
/// (`many_to_many`). Returns how many it marked.
pub fn supersede_ended_relations(schema: &OntologySchema, rels: &mut [Relation]) -> usize {
    let mut slots: HashMap<(String, u8, String), Vec<usize>> = HashMap::new();
    for (i, r) in rels.iter().enumerate() {
        if !r.properties.contains_key("valid_until") && !r.properties.contains_key("valid_from") {
            continue;
        }
        let card = schema.cardinality_of(&r.relation_type);
        let by_source = card.is_none_or(|c| c.single_target());
        let by_target = card.is_some_and(|c| c.single_source());
        let mut push = |side: u8, end: String| {
            slots
                .entry((r.relation_type.clone(), side, end))
                .or_default()
                .push(i)
        };
        if by_source {
            push(0, r.source_id.clone());
        }
        if by_target {
            push(1, r.target_id.clone());
        }
        if !by_source && !by_target {
            push(2, format!("{}\u{1f}{}", r.source_id, r.target_id));
        }
    }
    let mut ended: Vec<usize> = Vec::new();
    for members in slots.values().filter(|m| m.len() > 1) {
        for &a in members {
            if rels[a].status.is_some() {
                continue;
            }
            if members
                .iter()
                .any(|&b| b != a && ended_before(&rels[a].properties, &rels[b].properties))
            {
                ended.push(a);
            }
        }
    }
    ended.sort_unstable();
    ended.dedup();
    for &i in &ended {
        rels[i].status = Some(FactStatus::Superseded);
        debug!(relation = %rels[i].id, "relation ended where another of its slot starts; superseded");
    }
    ended.len()
}

/// Marks superseded every entity version that ended where another version of the same
/// `key` starts. Returns how many it marked.
pub fn supersede_ended_versions(entities: &mut [Entity], key: impl Fn(&Entity) -> String) -> usize {
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, e) in entities.iter().enumerate() {
        if e.properties.contains_key("valid_until") || e.properties.contains_key("valid_from") {
            groups.entry(key(e)).or_default().push(i);
        }
    }
    let mut ended: Vec<usize> = Vec::new();
    for members in groups.values().filter(|m| m.len() > 1) {
        for &a in members {
            if entities[a].status.is_none()
                && members.iter().any(|&b| {
                    b != a && ended_before(&entities[a].properties, &entities[b].properties)
                })
            {
                ended.push(a);
            }
        }
    }
    for &i in &ended {
        entities[i].status = Some(FactStatus::Superseded);
        debug!(entity = %entities[i].id, "entity version ended where a newer one starts; superseded");
    }
    ended.len()
}

/// A mention with no status that repeats a superseded or retracted version (same `key`,
/// and every value both state agrees) is that version: it takes its status. A mention
/// that only names a retracted fact (no values) takes it too when no other mention of
/// that key holds a value. Returns how many mentions it marked.
pub fn adopt_retired_duplicates(entities: &mut [Entity], key: impl Fn(&Entity) -> String) -> usize {
    if entities.iter().all(|e| e.status.is_none()) {
        return 0;
    }
    let keys: Vec<String> = entities.iter().map(&key).collect();
    let valued = |e: &Entity| e.properties.keys().any(|k| k != "name");
    // Retired versions by key, and the keys a current mention gives values for: looked up
    // per mention, so a table of many rows is not compared pair by pair.
    let mut retired: HashMap<&str, Vec<(usize, FactStatus)>> = HashMap::new();
    let mut valued_now: HashSet<&str> = HashSet::new();
    for (i, e) in entities.iter().enumerate() {
        match e.status {
            Some(st) => retired.entry(&keys[i]).or_default().push((i, st)),
            None if valued(e) => {
                valued_now.insert(&keys[i]);
            }
            None => {}
        }
    }
    let mut adopt: Vec<(usize, FactStatus, Option<String>)> = Vec::new();
    for (i, e) in entities.iter().enumerate() {
        if e.status.is_some() {
            continue;
        }
        let key = keys[i].as_str();
        for &(j, st) in retired.get(key).into_iter().flatten() {
            let r = &entities[j];
            let shared: Vec<&String> = e
                .properties
                .keys()
                .filter(|k| *k != "name" && r.properties.contains_key(*k))
                .collect();
            let agrees = !shared.is_empty()
                && shared
                    .iter()
                    .all(|k| crate::ir::same_value(&e.properties[*k], &r.properties[*k]));
            let names_retracted =
                st == FactStatus::Retracted && !valued(e) && !valued_now.contains(key);
            if agrees || names_retracted {
                adopt.push((i, st, r.retracted_reason.clone()));
                break;
            }
        }
    }
    for (i, st, reason) in &adopt {
        entities[*i].status = Some(*st);
        entities[*i].retracted_reason = reason.clone();
    }
    adopt.len()
}

/// What [`settle`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Settled {
    pub relations_superseded: usize,
    pub entities_superseded: usize,
}

/// Runs on every strategy's result: drops a `retracted_reason` without `retracted`, and
/// marks superseded the relations and entity versions that ended where a newer one of the
/// same key starts.
pub fn settle(ir: &mut OntologyIR) -> Settled {
    for (id, props) in ir
        .entities
        .iter()
        .map(|e| (&e.id, &e.properties))
        .chain(ir.relations.iter().map(|r| (&r.id, &r.properties)))
    {
        let parse = |key: &str| {
            props.get(key).map(|v| {
                v.as_str()
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
            })
        };
        let start = parse("recorded_at");
        let end = parse("superseded_at");
        let mut warn = |msg: &str| {
            let warning = format!("{id}: {msg}");
            if !ir.meta.warnings.contains(&warning) {
                ir.meta.warnings.push(warning);
            }
        };
        if start == Some(None) {
            warn("invalid recorded_at");
        }
        if end == Some(None) {
            warn("invalid superseded_at");
        }
        if end.is_some() && start.is_none() {
            warn("missing recorded_at");
        }
        if let (Some(Some(a)), Some(Some(b))) = (start, end) {
            if b <= a {
                warn("superseded_at must follow recorded_at");
            }
        }
    }
    for e in &mut ir.entities {
        if e.status != Some(FactStatus::Retracted) {
            e.retracted_reason = None;
        }
    }
    for r in &mut ir.relations {
        if r.status != Some(FactStatus::Retracted) {
            r.retracted_reason = None;
        }
    }
    let relations_superseded = supersede_ended_relations(&ir.schema, &mut ir.relations);
    let schema = &ir.schema;
    let entities_superseded = supersede_ended_versions(&mut ir.entities, |e| {
        format!(
            "{}\u{1f}{}",
            e.entity_type,
            crate::ir::entity_identity(schema, e)
        )
    });
    let settled = Settled {
        relations_superseded,
        entities_superseded,
    };
    if relations_superseded + entities_superseded > 0 {
        info!(
            relations = relations_superseded,
            entities = entities_superseded,
            "facts that ended where a newer one starts marked superseded"
        );
    }
    settled
}

/// What [`keep_current`] left out.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LeftOut {
    /// Entities with a `status` (`superseded` or `retracted`).
    pub entities: usize,
    /// Relations with a `status`.
    pub relations: usize,
    /// Current relations with an end among the entities left out.
    pub dangling: usize,
}

impl LeftOut {
    pub fn total(&self) -> usize {
        self.entities + self.relations + self.dangling
    }
}

/// Keeps only the facts that hold now (`current_only`): drops every entity and relation
/// with a `status`, then every relation with an end among the dropped entities. A held
/// relation's end id that named a dropped entity is cleared, as for an end that was never
/// in `entities`. The rest keep their order. When anything was dropped, the counts go to
/// `meta.warnings`, so the output's keys stay those of the contract.
pub fn keep_current(ir: &mut OntologyIR) -> LeftOut {
    let mut gone: std::collections::HashSet<String> = std::collections::HashSet::new();
    ir.entities.retain(|e| {
        if e.status.is_none() {
            return true;
        }
        gone.insert(e.id.clone());
        false
    });
    let mut out = LeftOut {
        entities: gone.len(),
        ..Default::default()
    };
    // An id a current entity still has (two versions sharing one id) is not gone.
    for e in &ir.entities {
        gone.remove(&e.id);
    }
    ir.relations.retain(|r| {
        if r.status.is_some() {
            out.relations += 1;
            false
        } else if gone.contains(&r.source_id) || gone.contains(&r.target_id) {
            out.dangling += 1;
            false
        } else {
            true
        }
    });
    if !gone.is_empty() {
        for h in ir.held.iter_mut().filter(|h| h.kind == "relation") {
            for id in [&mut h.ends.source_id, &mut h.ends.target_id] {
                if id.as_ref().is_some_and(|i| gone.contains(i)) {
                    *id = None;
                }
            }
        }
    }
    if out.total() > 0 {
        let note = format!(
            "current_only: left out {} superseded or retracted entit{}, {} superseded or retracted relation{} and {} relation{} with an end left out",
            out.entities,
            if out.entities == 1 { "y" } else { "ies" },
            out.relations,
            if out.relations == 1 { "" } else { "s" },
            out.dangling,
            if out.dangling == 1 { "" } else { "s" },
        );
        if !ir.meta.warnings.contains(&note) {
            ir.meta.warnings.push(note);
        }
    }
    info!(
        entities = out.entities,
        relations = out.relations,
        dangling = out.dangling,
        kept_entities = ir.entities.len(),
        kept_relations = ir.relations.len(),
        "current_only: superseded and retracted facts left out of the property graph"
    );
    out
}

/// Adds `status` and `retracted_reason` to the entity and relation objects of an
/// extraction JSON schema ([`OntologySchema::compile_json_schema`]).
pub fn json_schema_with_status(mut schema: Value) -> Value {
    for list in ["entities", "relations"] {
        if let Some(props) = schema
            .pointer_mut(&format!("/properties/{list}/items/properties"))
            .and_then(Value::as_object_mut)
        {
            props.insert(
                "status".into(),
                serde_json::json!({"type": "string", "enum": ["superseded", "retracted"]}),
            );
            props.insert(
                "retracted_reason".into(),
                serde_json::json!({"type": "string"}),
            );
        }
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `keep_current` drops facts with a status and the relations that end at a dropped
    /// entity, clears a held relation's end id that named one, and keeps the order.
    #[test]
    fn keep_current_drops_retired_facts_and_their_edges() {
        let mut ir: OntologyIR = serde_json::from_value(json!({
            "meta": {"input_modality": "text", "schema_mode": "strict", "extraction_strategy": "t",
                     "cache_hit": false, "provider": "t", "model_used": "m", "elapsed_ms": 0},
            "schema": {"entity_types": [{"name": "O"}, {"name": "C"}], "relation_types": []},
            "entities": [
                {"id": "o1", "type": "O"}, {"id": "c1", "type": "C"},
                {"id": "o2", "type": "O", "status": "retracted", "retracted_reason": "dup"},
                {"id": "c2", "type": "C"}
            ],
            "relations": [
                {"id": "r1", "type": "BY", "source_id": "o1", "target_id": "c1", "status": "superseded"},
                {"id": "r2", "type": "BY", "source_id": "o1", "target_id": "c2"},
                {"id": "r3", "type": "BY", "source_id": "o2", "target_id": "c2"}
            ],
            "held": [{"kind": "relation", "type": "BY", "name": "o2 -> c1", "reason": "schema_violation",
                      "source_id": "o2", "target_id": "c1"}]
        }))
        .unwrap();
        let out = keep_current(&mut ir);
        assert_eq!(
            out,
            LeftOut {
                entities: 1,
                relations: 1,
                dangling: 1
            }
        );
        let ids = |v: Vec<&str>| v.into_iter().map(String::from).collect::<Vec<_>>();
        assert_eq!(
            ir.entities.iter().map(|e| e.id.clone()).collect::<Vec<_>>(),
            ids(vec!["o1", "c1", "c2"])
        );
        assert_eq!(
            ir.relations
                .iter()
                .map(|r| r.id.clone())
                .collect::<Vec<_>>(),
            ids(vec!["r2"])
        );
        assert_eq!(ir.held[0].ends.source_id, None);
        assert_eq!(ir.held[0].ends.target_id.as_deref(), Some("c1"));
        assert_eq!(ir.meta.warnings.len(), 1);
        // Nothing to leave out: no note.
        let before = ir.meta.warnings.clone();
        assert_eq!(keep_current(&mut ir).total(), 0);
        assert_eq!(ir.meta.warnings, before);
        // HTTP and gRPC take it as `options.current_only`.
        let o = crate::schema::ExtractionOptions::parse(r#"{"current_only": true}"#).unwrap();
        assert!(o.current_only);
        assert!(
            !crate::schema::ExtractionOptions::parse("{}")
                .unwrap()
                .current_only
        );
    }

    #[test]
    fn spellings_parse_and_current_words_do_not() {
        for s in ["superseded", "Replaced", "old", "정정 전", "정정"] {
            assert_eq!(parse(s), Some(FactStatus::Superseded), "{s}");
        }
        for s in ["withdrawn", "Cancelled", "VOID", "취소", "철회됨", "무효"] {
            assert_eq!(parse(s), Some(FactStatus::Retracted), "{s}");
        }
        for s in ["current", "corrected", "new", "active", ""] {
            assert_eq!(parse(s), None, "{s}");
        }
    }

    #[test]
    fn cues_are_whole_words() {
        assert!(has_correction_cue("Rent was corrected to 1,200."));
        assert!(has_withdrawal_cue("The taxi claim is withdrawn."));
        assert!(has_withdrawal_cue("택시비 청구는 취소되었다"));
        assert!(!has_withdrawal_cue("Avoid heavy lifting."));
        assert!(!asks_for_status("The Tidepool Mug is no longer sold."));
        assert!(asks_for_status("임대료 정정: 1,200"));
    }

    #[test]
    fn a_claim_without_evidence_is_dropped() {
        assert_eq!(
            accept(Some(FactStatus::Retracted), &["Taxi fare 50"], None),
            (None, None)
        );
        assert_eq!(
            accept(
                Some(FactStatus::Retracted),
                &["rent corrected to 1,200"],
                None
            ),
            (Some(FactStatus::Superseded), None)
        );
        let (s, r) = accept(
            Some(FactStatus::Retracted),
            &[
                "Taxi fare 50",
                "The taxi fare is withdrawn: it was a personal trip.",
            ],
            Some("it was a personal trip"),
        );
        assert_eq!(s, Some(FactStatus::Retracted));
        assert_eq!(r.as_deref(), Some("it was a personal trip"));
    }

    #[test]
    fn a_declared_status_property_is_data() {
        let decl: BTreeMap<String, PropertyDef> = serde_json::from_value(
            json!({"status": {"type": "string", "enum_values": ["open", "cancelled"]}}),
        )
        .unwrap();
        let mut props = json!({"status": "cancelled"}).as_object().unwrap().clone();
        assert_eq!(
            take_claim(&json!({}), &mut props, Some(&decl)),
            (None, None)
        );
        assert_eq!(props["status"], "cancelled");
        let mut props = json!({"status": "superseded", "retracted_reason": "x"})
            .as_object()
            .unwrap()
            .clone();
        let (s, r) = take_claim(&json!({}), &mut props, None);
        assert_eq!(s, Some(FactStatus::Superseded));
        assert_eq!(r.as_deref(), Some("x"));
        assert!(props.is_empty());
    }

    #[test]
    fn sentence_around_takes_the_next_sentence_too() {
        let t = "Rent 1,000. It was corrected to 1,200. Utilities 300.";
        assert_eq!(
            sentence_around(t, 0, 4),
            "Rent 1,000. It was corrected to 1,200."
        );
    }
}
