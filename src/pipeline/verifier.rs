//! Swappable evidence verifiers.
//!
//! A [`Verifier`] decides which candidate facts the source supports. It runs once per
//! request, after the strategy, on every text fact the strategy accepted and on every
//! candidate it held back for `evidence_not_found`:
//!
//! * `exact` (default): keeps the strategy's own exact-quote check as it is, so results
//!   and benchmark numbers do not change.
//! * `fuzzy`: re-checks each fact with a quote match that ignores case, whitespace,
//!   punctuation and Unicode compatibility forms, falling back to the fact's names.
//! * `off`: no evidence check. Held candidates come back and every fact is marked
//!   `accepted_by: unchecked`.
//! * a plugin: any program that reads one JSON request on stdin and prints its verdicts
//!   (protocol `1`, see `examples/plugins/README.md`).
//!
//! A fact a verifier rejects goes to `held` with reason `evidence_not_found` and the
//! verifier's name and reason in `detail`. Facts read from pictures, audio or video are
//! not text claims and pass through unchanged.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tracing::{info, warn};
use unicode_normalization::UnicodeNormalization;

use crate::error::{EngineError, Result};
use crate::ir::{
    stable_entity_id, stable_relation_id, Entity, FactLineage, HeldFact, HeldReason, Modality,
    OntologyIR, Relation,
};
use crate::pipeline::grounded_v2::verify::{find_exact, normalize};
use crate::pipeline::plugin::{run_command, PluginStrategyConfig, PROTOCOL_VERSION};

/// The verifier a request gets when it names none.
pub const DEFAULT_VERIFIER: &str = "exact";

/// One fact put to a verifier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Claim {
    /// Stable within one request: `e<N>`, `r<N>`, `he<N>` or `hr<N>` (held candidates).
    pub id: String,
    /// `entity` or `relation`.
    pub kind: String,
    #[serde(rename = "type")]
    pub fact_type: String,
    /// Entity name, or the relation's `source -> target` names.
    pub name: String,
    /// Relation ends by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Other names of the entity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// The quote the strategy cited, when it cited one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    /// Where in the source the fact was found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator: Option<String>,
    /// True for a candidate the strategy held back (it failed the strategy's own check).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub held: bool,
}

/// A verifier's answer for one claim.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Verdict {
    pub id: String,
    pub accept: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[async_trait]
pub trait Verifier: Send + Sync {
    fn name(&self) -> &str;

    /// One line for `ontology-anything verifiers`.
    fn describe(&self) -> Option<String> {
        None
    }

    /// What `lineage.accepted_by` says for a fact this verifier accepts.
    fn check_name(&self) -> String {
        format!("plugin:{}", self.name())
    }

    /// True when the strategy's own verdicts stand and no pass runs (`exact`).
    fn keeps_strategy_verdicts(&self) -> bool {
        false
    }

    /// Verdicts for `claims` against `source` (the text chunks of the input). A claim
    /// with no verdict keeps its current state.
    async fn verify(&self, source: &[String], claims: &[Claim]) -> Result<Vec<Verdict>>;
}

/// The strategy's exact-quote check, unchanged.
pub struct ExactVerifier;

#[async_trait]
impl Verifier for ExactVerifier {
    fn name(&self) -> &str {
        "exact"
    }
    fn describe(&self) -> Option<String> {
        Some("the strategy's exact-quote check (default; results unchanged)".into())
    }
    fn check_name(&self) -> String {
        "exact_quote_verifier".into()
    }
    fn keeps_strategy_verdicts(&self) -> bool {
        true
    }
    async fn verify(&self, _source: &[String], _claims: &[Claim]) -> Result<Vec<Verdict>> {
        Ok(Vec::new())
    }
}

/// NFKC, then [`normalize`] (lowercase, punctuation to gaps, whitespace collapsed).
pub fn fold(s: &str) -> String {
    normalize(&s.nfkc().collect::<String>())
}

/// Quote match that ignores case, whitespace, punctuation and Unicode compatibility forms.
pub struct FuzzyVerifier;

/// Characters two relation ends may sit apart in one chunk and still count as stated
/// together when the claim cites no quote.
const FUZZY_PAIR_WINDOW: usize = 400;

impl FuzzyVerifier {
    fn check(hay: &[Vec<char>], c: &Claim) -> std::result::Result<(), String> {
        let find = |chunk: &[char], s: &str| -> Option<usize> {
            let n: Vec<char> = fold(s).chars().collect();
            find_exact(chunk, &n)
        };
        if let Some(ev) = c.evidence.as_deref().filter(|e| !e.trim().is_empty()) {
            if hay.iter().any(|h| find(h, ev).is_some()) {
                return Ok(());
            }
        }
        if c.kind == "relation" {
            let (Some(s), Some(t)) = (c.source.as_deref(), c.target.as_deref()) else {
                return Err("relation ends unknown".into());
            };
            for h in hay {
                if let (Some(a), Some(b)) = (find(h, s), find(h, t)) {
                    if a.abs_diff(b) <= FUZZY_PAIR_WINDOW {
                        return Ok(());
                    }
                }
            }
            return Err("quote and both ends not found together in the source".into());
        }
        let names = std::iter::once(c.name.as_str()).chain(c.aliases.iter().map(String::as_str));
        for n in names {
            if hay.iter().any(|h| find(h, n).is_some()) {
                return Ok(());
            }
        }
        Err("neither quote nor name found in the source".into())
    }
}

#[async_trait]
impl Verifier for FuzzyVerifier {
    fn name(&self) -> &str {
        "fuzzy"
    }
    fn describe(&self) -> Option<String> {
        Some("quote match ignoring case, whitespace, punctuation and Unicode forms".into())
    }
    fn check_name(&self) -> String {
        "fuzzy_quote_verifier".into()
    }
    async fn verify(&self, source: &[String], claims: &[Claim]) -> Result<Vec<Verdict>> {
        let hay: Vec<Vec<char>> = source.iter().map(|t| fold(t).chars().collect()).collect();
        Ok(claims
            .iter()
            .map(|c| match Self::check(&hay, c) {
                Ok(()) => Verdict {
                    id: c.id.clone(),
                    accept: true,
                    reason: None,
                },
                Err(r) => Verdict {
                    id: c.id.clone(),
                    accept: false,
                    reason: Some(r),
                },
            })
            .collect())
    }
}

/// No evidence check: every candidate is kept and marked unchecked.
pub struct OffVerifier;

#[async_trait]
impl Verifier for OffVerifier {
    fn name(&self) -> &str {
        "off"
    }
    fn describe(&self) -> Option<String> {
        Some("no evidence check; facts are marked accepted_by: unchecked".into())
    }
    fn check_name(&self) -> String {
        "unchecked".into()
    }
    async fn verify(&self, _source: &[String], claims: &[Claim]) -> Result<Vec<Verdict>> {
        Ok(claims
            .iter()
            .map(|c| Verdict {
                id: c.id.clone(),
                accept: true,
                reason: None,
            })
            .collect())
    }
}

/// An external program as a verifier: one JSON request on stdin, `{"verdicts": [...]}`
/// on stdout. Same config shape and runner as plugin strategies.
pub struct CommandVerifier {
    config: PluginStrategyConfig,
}

impl CommandVerifier {
    pub fn new(config: PluginStrategyConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }
}

#[derive(Deserialize)]
struct VerifierResponse {
    #[serde(default)]
    verdicts: Vec<Verdict>,
}

#[async_trait]
impl Verifier for CommandVerifier {
    fn name(&self) -> &str {
        &self.config.name
    }
    fn describe(&self) -> Option<String> {
        self.config.description.clone()
    }
    async fn verify(&self, source: &[String], claims: &[Claim]) -> Result<Vec<Verdict>> {
        let chunks: Vec<Value> = source
            .iter()
            .enumerate()
            .map(|(i, t)| json!({"chunk_id": i, "text": t}))
            .collect();
        let request = json!({
            "protocol": PROTOCOL_VERSION,
            "verifier": self.config.name,
            "source": {"chunks": chunks},
            "claims": claims,
        });
        let env = [
            ("OA_VERIFIER_PROTOCOL", PROTOCOL_VERSION.to_string()),
            ("OA_VERIFIER_NAME", self.config.name.clone()),
        ];
        let out = run_command(
            &self.config,
            "verifier",
            &env,
            serde_json::to_vec(&request).unwrap_or_default(),
        )
        .await?;
        let resp: VerifierResponse = serde_json::from_slice(&out).map_err(|e| {
            EngineError::Internal(format!(
                "verifier '{}' printed invalid JSON on stdout ({e})",
                self.config.name
            ))
        })?;
        Ok(resp.verdicts)
    }
}

/// One row of [`VerifierRegistry::list`].
#[derive(Debug, Clone, Serialize)]
pub struct VerifierInfo {
    pub name: String,
    pub default: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

pub struct VerifierRegistry {
    verifiers: HashMap<String, Arc<dyn Verifier>>,
}

impl Default for VerifierRegistry {
    fn default() -> Self {
        let mut reg = Self {
            verifiers: HashMap::new(),
        };
        reg.register(Arc::new(ExactVerifier));
        reg.register(Arc::new(FuzzyVerifier));
        reg.register(Arc::new(OffVerifier));
        reg
    }
}

impl VerifierRegistry {
    pub fn register(&mut self, v: Arc<dyn Verifier>) {
        tracing::debug!(verifier = v.name(), "verifier registered");
        self.verifiers.insert(v.name().to_string(), v);
    }

    /// Looks up a verifier; an empty name means `exact`.
    pub fn get(&self, name: &str) -> Result<Arc<dyn Verifier>> {
        let key = match name.trim() {
            "" => DEFAULT_VERIFIER,
            n => n,
        };
        self.verifiers.get(key).cloned().ok_or_else(|| {
            let mut names: Vec<&str> = self.verifiers.keys().map(String::as_str).collect();
            names.sort();
            EngineError::BadRequest(format!(
                "unknown verifier: '{key}' (known: {})",
                names.join(", ")
            ))
        })
    }

    pub fn list(&self) -> Vec<VerifierInfo> {
        let mut rows: Vec<VerifierInfo> = self
            .verifiers
            .values()
            .map(|v| VerifierInfo {
                name: v.name().to_string(),
                default: v.name() == DEFAULT_VERIFIER,
                description: v.describe(),
            })
            .collect();
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        rows
    }
}

fn is_text(p: Option<&crate::ir::Provenance>) -> bool {
    p.is_none_or(|p| p.modality == Modality::Text)
}

/// Splits a held relation's `source -> target` name.
fn ends(name: &str) -> Option<(&str, &str)> {
    let (s, t) = name.split_once(" -> ")?;
    Some((s.trim(), t.trim()))
}

/// Runs `verifier` over `ir`'s text facts and held `evidence_not_found` candidates.
/// `source` holds the input's text chunks; `lineage` is stamped on facts it brings back.
pub async fn apply(
    ir: &mut OntologyIR,
    verifier: &dyn Verifier,
    source: &[String],
    lineage: &FactLineage,
) -> Result<()> {
    ir.meta.verifier = Some(verifier.name().to_string());
    if verifier.keeps_strategy_verdicts() {
        return Ok(());
    }
    let names: HashMap<String, String> = ir
        .entities
        .iter()
        .map(|e| {
            (
                e.id.clone(),
                e.display_name().unwrap_or_else(|| e.id.clone()),
            )
        })
        .collect();
    let mut claims: Vec<Claim> = Vec::new();
    for (i, e) in ir.entities.iter().enumerate() {
        if !is_text(e.provenance.first()) {
            continue;
        }
        claims.push(Claim {
            id: format!("e{i}"),
            kind: "entity".into(),
            fact_type: e.entity_type.clone(),
            name: names[&e.id].clone(),
            source: None,
            target: None,
            aliases: e.aliases.clone(),
            evidence: e.provenance.iter().find_map(|p| p.evidence.clone()),
            locator: e.provenance.first().map(|p| p.to_locator()),
            held: false,
        });
    }
    for (i, r) in ir.relations.iter().enumerate() {
        if !is_text(r.provenance.first()) {
            continue;
        }
        let s = names.get(&r.source_id).cloned();
        let t = names.get(&r.target_id).cloned();
        claims.push(Claim {
            id: format!("r{i}"),
            kind: "relation".into(),
            fact_type: r.relation_type.clone(),
            name: format!(
                "{} -> {}",
                s.as_deref().unwrap_or(&r.source_id),
                t.as_deref().unwrap_or(&r.target_id)
            ),
            source: s,
            target: t,
            aliases: Vec::new(),
            evidence: r.provenance.iter().find_map(|p| p.evidence.clone()),
            locator: r.provenance.first().map(|p| p.to_locator()),
            held: false,
        });
    }
    for (i, h) in ir.held.iter().enumerate() {
        if h.reason != HeldReason::EvidenceNotFound || !is_text(h.provenance.as_ref()) {
            continue;
        }
        let rel = h.kind == "relation";
        let (s, t) = match ends(&h.name) {
            Some((s, t)) if rel => (Some(s.to_string()), Some(t.to_string())),
            _ => (None, None),
        };
        claims.push(Claim {
            id: format!("{}{i}", if rel { "hr" } else { "he" }),
            kind: h.kind.clone(),
            fact_type: h.fact_type.clone(),
            name: h.name.clone(),
            source: s,
            target: t,
            aliases: Vec::new(),
            evidence: h.provenance.as_ref().and_then(|p| p.evidence.clone()),
            locator: h.provenance.as_ref().map(|p| p.to_locator()),
            held: true,
        });
    }
    if claims.is_empty() {
        return Ok(());
    }
    let verdicts: HashMap<String, Verdict> = verifier
        .verify(source, &claims)
        .await?
        .into_iter()
        .map(|v| (v.id.clone(), v))
        .collect();
    let check = verifier.check_name();
    let detail = |v: &Verdict| json!({"verifier": verifier.name(), "reason": v.reason.clone().unwrap_or_default()});

    // 1. Accepted facts the verifier rejects go to held.
    let mut rejected_entities: HashSet<String> = HashSet::new();
    let mut held_new: Vec<HeldFact> = Vec::new();
    let mut keep_e = Vec::with_capacity(ir.entities.len());
    for (i, mut e) in std::mem::take(&mut ir.entities).into_iter().enumerate() {
        match verdicts.get(&format!("e{i}")) {
            Some(v) if !v.accept => {
                held_new.push(HeldFact {
                    ends: Default::default(),
                    kind: "entity".into(),
                    fact_type: e.entity_type.clone(),
                    name: e.display_name().unwrap_or_else(|| e.id.clone()),
                    reason: HeldReason::EvidenceNotFound,
                    confidence: e.confidence,
                    provenance: e.provenance.first().cloned(),
                    detail: Some(detail(v)),
                });
                rejected_entities.insert(e.id);
            }
            Some(_) => {
                let l = e.lineage.get_or_insert_with(|| Box::new(lineage.clone()));
                if l.is_pending() {
                    let derived = l.derived_from.take();
                    **l = lineage.clone();
                    l.derived_from = derived;
                }
                l.accepted_by = check.clone();
                keep_e.push(e);
            }
            None => keep_e.push(e),
        }
    }
    ir.entities = keep_e;
    let mut keep_r = Vec::with_capacity(ir.relations.len());
    for (i, mut r) in std::mem::take(&mut ir.relations).into_iter().enumerate() {
        let verdict = verdicts.get(&format!("r{i}"));
        let orphan =
            rejected_entities.contains(&r.source_id) || rejected_entities.contains(&r.target_id);
        let rejected = verdict.filter(|v| !v.accept);
        if rejected.is_some() || orphan {
            let name_of = |id: &str| names.get(id).cloned().unwrap_or_else(|| id.to_string());
            held_new.push(HeldFact {
                ends: Default::default(),
                kind: "relation".into(),
                fact_type: r.relation_type.clone(),
                name: format!("{} -> {}", name_of(&r.source_id), name_of(&r.target_id)),
                reason: HeldReason::EvidenceNotFound,
                confidence: r.confidence,
                provenance: r.provenance.first().cloned(),
                detail: Some(match rejected {
                    Some(v) => detail(v),
                    None => json!({"verifier": verifier.name(), "reason": "an end was rejected"}),
                }),
            });
            continue;
        }
        if verdict.is_some() {
            let l = r.lineage.get_or_insert_with(|| Box::new(lineage.clone()));
            if l.is_pending() {
                let derived = l.derived_from.take();
                **l = lineage.clone();
                l.derived_from = derived;
            }
            l.accepted_by = check.clone();
        }
        keep_r.push(r);
    }
    ir.relations = keep_r;

    // 2. Held candidates the verifier accepts come back: entities first, so relations
    // can find their ends among them.
    let mut accepted_lineage = lineage.clone();
    accepted_lineage.accepted_by = check.clone();
    let mut promoted = 0usize;
    let held = std::mem::take(&mut ir.held);
    let mut back_rel: Vec<&HeldFact> = Vec::new();
    let mut still: Vec<HeldFact> = Vec::with_capacity(held.len());
    let accepted = |i: usize, kind: &str| {
        verdicts
            .get(&format!("{kind}{i}"))
            .is_some_and(|v| v.accept)
    };
    for (i, h) in held.iter().enumerate() {
        if h.kind == "entity" && accepted(i, "he") {
            let id = stable_entity_id(&h.fact_type, &h.name);
            if !ir.entities.iter().any(|e| e.id == id) {
                let mut props = std::collections::BTreeMap::new();
                props.insert("name".to_string(), Value::String(h.name.clone()));
                ir.entities.push(Entity {
                    typed_by_source: false,
                    id,
                    entity_type: h.fact_type.clone(),
                    properties: props,
                    aliases: Vec::new(),
                    provenance: h.provenance.clone().into_iter().collect(),
                    confidence: h.confidence,
                    lineage: Some(Box::new(accepted_lineage.clone())),
                    status: None,
                    retracted_reason: None,
                });
                promoted += 1;
            }
        } else if h.kind == "relation" && accepted(i, "hr") {
            back_rel.push(h);
        }
    }
    let by_name: HashMap<String, String> = ir
        .entities
        .iter()
        .map(|e| {
            (
                fold(&e.display_name().unwrap_or_else(|| e.id.clone())),
                e.id.clone(),
            )
        })
        .collect();
    let mut placed: HashSet<*const HeldFact> = HashSet::new();
    for h in back_rel {
        let Some((s, t)) = ends(&h.name) else {
            continue;
        };
        let (Some(sid), Some(tid)) = (by_name.get(&fold(s)), by_name.get(&fold(t))) else {
            continue;
        };
        let id = stable_relation_id(&h.fact_type, sid, tid);
        if !ir
            .relations
            .iter()
            .any(|r| r.relation_type == h.fact_type && &r.source_id == sid && &r.target_id == tid)
        {
            ir.relations.push(Relation {
                roles: Default::default(),
                id,
                relation_type: h.fact_type.clone(),
                source_id: sid.clone(),
                target_id: tid.clone(),
                properties: Default::default(),
                provenance: h.provenance.clone().into_iter().collect(),
                confidence: h.confidence,
                lineage: Some(Box::new(accepted_lineage.clone())),
                status: None,
                retracted_reason: None,
            });
            promoted += 1;
        }
        placed.insert(h as *const HeldFact);
    }
    for (i, h) in held.iter().enumerate() {
        let back = (h.kind == "entity" && accepted(i, "he")) || placed.contains(&(h as *const _));
        if !back {
            still.push(h.clone());
        }
    }
    let rejected = held_new.len();
    still.extend(held_new);
    ir.held = still;
    info!(
        verifier = verifier.name(),
        claims = claims.len(),
        promoted,
        rejected,
        entities = ir.entities.len(),
        relations = ir.relations.len(),
        "verifier pass done"
    );
    if verdicts.is_empty() {
        warn!(
            verifier = verifier.name(),
            "verifier returned no verdicts; facts kept as the strategy left them"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExtractionMeta, Provenance};
    use crate::schema::{OntologySchema, SchemaMode};

    fn ent(id: &str, ty: &str, name: &str, ev: Option<&str>) -> Entity {
        let mut p = Provenance::empty(Modality::Text);
        p.evidence = ev.map(str::to_string);
        let mut props = std::collections::BTreeMap::new();
        props.insert("name".into(), json!(name));
        Entity {
            typed_by_source: false,
            id: id.into(),
            entity_type: ty.into(),
            properties: props,
            aliases: vec![],
            provenance: vec![p],
            confidence: Some(0.9),
            lineage: None,
            status: None,
            retracted_reason: None,
        }
    }

    fn held(kind: &str, ty: &str, name: &str, ev: &str) -> HeldFact {
        let mut p = Provenance::empty(Modality::Text);
        p.evidence = Some(ev.into());
        p.verified = Some(false);
        HeldFact {
            ends: Default::default(),
            kind: kind.into(),
            fact_type: ty.into(),
            name: name.into(),
            reason: HeldReason::EvidenceNotFound,
            confidence: Some(0.5),
            provenance: Some(p),
            detail: None,
        }
    }

    fn ir() -> OntologyIR {
        OntologyIR {
            meta: ExtractionMeta {
                source_encoding: None,
                source_encoding_method: None,
                entity_typing: None,
                schema_derived_from: None,
                schema_not_exported: None,
                schema_contradictions: Vec::new(),
                property_rule_added: Vec::new(),
                input_modality: Modality::Text,
                schema_mode: SchemaMode::Auto,
                extraction_strategy: "t".into(),
                cache_hit: false,
                provider: "p".into(),
                model_used: "m".into(),
                elapsed_ms: 0,
                cost_usd: None,
                tokens_in: None,
                tokens_out: None,
                ai_calls: None,
                route: None,
                warnings: vec![],
                partial: false,
                source_blake3: None,
                source_tags: Default::default(),
                verifier: None,
            },
            schema: OntologySchema::default(),
            entities: vec![
                ent("a", "Person", "Zoë Müller", Some("ZOË  MÜLLER leads")),
                ent("b", "Organization", "Ghost Corp", Some("Ghost Corp hires")),
            ],
            relations: vec![],
            proposed_extensions: Default::default(),
            source: Default::default(),
            passages: vec![],
            glossary: vec![],
            held: vec![
                held("entity", "Project", "Atlas", "the Atlas project"),
                held(
                    "relation",
                    "LEADS",
                    "Zoë Müller -> Atlas",
                    "Zoë Müller leads Atlas",
                ),
            ],
        }
    }

    const SOURCE: &str = "Zoë Müller leads\nthe ATLAS project.";

    #[tokio::test]
    async fn exact_changes_nothing() {
        let mut x = ir();
        let before = serde_json::to_value(&x.entities).unwrap();
        apply(
            &mut x,
            &ExactVerifier,
            &[SOURCE.into()],
            &FactLineage::default(),
        )
        .await
        .unwrap();
        assert_eq!(serde_json::to_value(&x.entities).unwrap(), before);
        assert_eq!(x.held.len(), 2);
        assert_eq!(x.meta.verifier.as_deref(), Some("exact"));
    }

    #[tokio::test]
    async fn fuzzy_ignores_case_space_and_unicode_and_holds_the_rest() {
        let mut x = ir();
        apply(
            &mut x,
            &FuzzyVerifier,
            &[SOURCE.into()],
            &FactLineage::default(),
        )
        .await
        .unwrap();
        let names: Vec<String> = x.entities.iter().filter_map(|e| e.display_name()).collect();
        assert!(names.contains(&"Zoë Müller".to_string()), "{names:?}");
        assert!(
            names.contains(&"Atlas".to_string()),
            "held Atlas comes back: {names:?}"
        );
        assert!(!names.contains(&"Ghost Corp".to_string()));
        let ghost = x.held.iter().find(|h| h.name == "Ghost Corp").unwrap();
        assert_eq!(ghost.reason, HeldReason::EvidenceNotFound);
        assert_eq!(ghost.detail.as_ref().unwrap()["verifier"], "fuzzy");
        assert_eq!(x.relations.len(), 1, "LEADS comes back between kept ends");
        assert!(x
            .entities
            .iter()
            .all(|e| e.lineage.as_ref().unwrap().accepted_by == "fuzzy_quote_verifier"));
    }

    #[tokio::test]
    async fn off_keeps_everything_and_marks_it_unchecked() {
        let mut x = ir();
        apply(
            &mut x,
            &OffVerifier,
            &[SOURCE.into()],
            &FactLineage::default(),
        )
        .await
        .unwrap();
        assert_eq!(x.entities.len(), 3);
        assert_eq!(x.relations.len(), 1);
        assert!(x.held.is_empty());
        assert!(x
            .entities
            .iter()
            .all(|e| e.lineage.as_ref().unwrap().accepted_by == "unchecked"));
    }

    #[test]
    fn registry_knows_the_built_ins_and_defaults_to_exact() {
        let r = VerifierRegistry::default();
        assert_eq!(r.get("").unwrap().name(), "exact");
        assert_eq!(r.get("fuzzy").unwrap().name(), "fuzzy");
        assert!(r.get("nope").is_err());
        assert_eq!(r.list().iter().filter(|v| v.default).count(), 1);
    }
}
