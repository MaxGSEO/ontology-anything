//! Per-fact lineage: which file, algorithm, models and check each fact comes from.
//! Stamped by the engine on each document part right after its strategy ran, so a fact
//! read from a chart image names the vision model and a table row the symbolic parser.

use serde::{Serialize, Serializer};

use crate::ir::{Entity, ExtractionMeta, FactLineage, Modality, OntologyIR, Provenance};
use crate::pipeline::deterministic::DETERMINISTIC_MODEL;

/// Checks that accept a fact read from the source's own structure (a table row, a SQL
/// column, an RDF `rdf:type`, a graph label) or put back by the schema-driven recovery:
/// its type comes from the source or the user's schema, not from a model.
const SOURCE_CHECKS: [&str; 3] = [
    "symbolic_parser",
    "schema_driven_recovery",
    "schema_candidate_recheck",
];

/// Model name in `ai:<model>` when a model typed a fact but no run names it.
const UNKNOWN_MODEL: &str = "unknown";

/// Who gave an entity its type, written as `by` on each `property_graph` entity (1.5) in
/// Meta Ontology Lean's actor syntax (MOL-132): `source` when the source's structure or
/// the user's schema states it, `ai:<model>` when a model chose it, quote-checked or
/// not (a quote shows the name is in the source, not that the type is right). MOL's
/// `isAiActor` reads `ai:<model>` as AI and `source` as not. Borrows the model name from
/// the fact's lineage or the run, so writing it allocates nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedBy<'a> {
    Source,
    Ai(&'a str),
}

impl<'a> TypedBy<'a> {
    /// The run's answer for a fact with no lineage of its own: a deterministic route or
    /// model is `source`, else the run's model.
    pub fn of_meta(meta: &'a ExtractionMeta) -> Self {
        if meta.route.as_deref() == Some("deterministic") || meta.model_used == DETERMINISTIC_MODEL
        {
            TypedBy::Source
        } else if meta.model_used.trim().is_empty() {
            TypedBy::Ai(UNKNOWN_MODEL)
        } else {
            TypedBy::Ai(&meta.model_used)
        }
    }

    /// The answer for a fact with `lineage`, falling back to `run` when it has none or
    /// only a reader's pending `derived_from`. A lineage merged from several parts unions
    /// their models and checks, so one part that read the type from the source makes it
    /// `source`; only when every part was a model is it `ai:` and the first model.
    pub fn of(lineage: Option<&'a FactLineage>, run: TypedBy<'a>) -> Self {
        let Some(l) = lineage.filter(|l| !l.is_pending()) else {
            return run;
        };
        if l.models.iter().any(|m| m == DETERMINISTIC_MODEL)
            || l.accepted_by.split('+').any(|a| SOURCE_CHECKS.contains(&a))
        {
            return TypedBy::Source;
        }
        match l.models.iter().find(|m| !m.trim().is_empty()) {
            Some(m) => TypedBy::Ai(m),
            None => match run {
                TypedBy::Ai(m) => TypedBy::Ai(m),
                TypedBy::Source => TypedBy::Ai(UNKNOWN_MODEL),
            },
        }
    }

    /// The answer for one entity: `source` when its type is marked as read from the
    /// source, else what its lineage says ([`TypedBy::of`]).
    pub fn of_entity(e: &'a Entity, run: TypedBy<'a>) -> Self {
        if e.typed_by_source {
            return TypedBy::Source;
        }
        TypedBy::of(e.lineage.as_deref(), run)
    }

    pub fn is_ai(self) -> bool {
        matches!(self, TypedBy::Ai(_))
    }
}

impl Serialize for TypedBy<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            TypedBy::Source => s.serialize_str("source"),
            TypedBy::Ai(m) => s.collect_str(&format_args!("ai:{m}")),
        }
    }
}

/// How many entities of one output a model typed and how many the source did, written
/// as `meta.entity_typed_by` when a model typed one or more.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct TypedByCount {
    pub ai: usize,
    pub source: usize,
}

impl TypedByCount {
    pub fn add(&mut self, by: TypedBy<'_>) {
        if by.is_ai() {
            self.ai += 1;
        } else {
            self.source += 1;
        }
    }
}

/// The line said on stderr and in `meta.warnings` when a model typed an entity.
pub const AI_TYPED_WARNING: &str = "entities typed by a model carry by: ai:<model>: Meta \
Ontology Lean (MOL-132) uses them as cases but never as the ground of a match; one human \
decision in decisions/ settles the mapping";

/// Lineage of a run before the per-fact check is known.
pub fn base(source_blake3: &str, strategy: &str, models: Vec<String>) -> FactLineage {
    FactLineage {
        source_blake3: source_blake3.to_string(),
        strategy: strategy.to_string(),
        models,
        accepted_by: String::new(),
        derived_from: None,
    }
}

fn accepted_by(prov: &[Provenance], deterministic: bool, decision: bool) -> &'static str {
    if deterministic {
        return "symbolic_parser";
    }
    if prov.iter().any(|p| p.verified == Some(true)) {
        return "exact_quote_verifier";
    }
    match prov.first().map(|p| p.modality) {
        Some(Modality::Image) => "vision_model",
        Some(Modality::Audio) | Some(Modality::Video) => "media_model",
        _ if decision => "decision_model",
        _ => "model",
    }
}

/// Resolved per-part lineage inputs so callers can either stamp an `OntologyIR` in
/// place or stamp each fact lazily during streaming serialization.
pub struct LineageStamp {
    base: FactLineage,
    deterministic: bool,
    decision: bool,
}

impl LineageStamp {
    pub fn for_ir(
        ir: &OntologyIR,
        source_blake3: &str,
        strategy: &str,
        used: (Vec<String>, bool),
        deterministic: bool,
    ) -> Self {
        let (mut models, decision) = used;
        if deterministic {
            models = vec![crate::pipeline::deterministic::DETERMINISTIC_MODEL.to_string()];
        } else if models.is_empty() && !ir.meta.model_used.is_empty() {
            models = vec![ir.meta.model_used.clone()];
        }
        let deterministic = deterministic || ir.meta.route.as_deref() == Some("deterministic");
        Self {
            base: base(source_blake3, strategy, models),
            deterministic,
            decision,
        }
    }

    pub fn build(&self, prov: &[Provenance]) -> FactLineage {
        let mut l = self.base.clone();
        l.accepted_by = self.accepted_by(prov).into();
        l
    }

    /// Stamps `lineage` when it has none or only a reader's `derived_from`, which it keeps.
    pub fn fill(&self, lineage: &mut Option<Box<FactLineage>>, prov: &[Provenance]) {
        match lineage {
            None => *lineage = Some(Box::new(self.build(prov))),
            Some(l) if l.is_pending() => {
                let derived = l.derived_from.take();
                **l = self.build(prov);
                l.derived_from = derived;
            }
            Some(_) => {}
        }
    }

    /// What `accepted_by` says for a fact with provenance `prov`: the only part of a
    /// stamped lineage that differs from fact to fact.
    pub fn accepted_by(&self, prov: &[Provenance]) -> &'static str {
        accepted_by(prov, self.deterministic, self.decision)
    }

    /// True when the part was read without a model: the source typed all its entities,
    /// also one that came with its own lineage.
    pub fn reads_source(&self) -> bool {
        self.deterministic
    }

    /// What `by` says for an entity this stamp gives its lineage: the same for every
    /// fact of the part, borrowed from the stamp's one model list.
    pub fn typed_by(&self) -> TypedBy<'_> {
        if self.deterministic {
            return TypedBy::Source;
        }
        TypedBy::of(Some(&self.base), TypedBy::Ai(UNKNOWN_MODEL))
    }
}

/// Sets `lineage` on every fact of one part that has none. `used` holds the models that
/// answered while the part was extracted and whether a decision model was among them;
/// `deterministic` is true for parts read without a model (tables, code, calendars).
pub fn stamp(
    ir: &mut OntologyIR,
    source_blake3: &str,
    strategy: &str,
    used: (Vec<String>, bool),
    deterministic: bool,
) {
    let s = LineageStamp::for_ir(ir, source_blake3, strategy, used, deterministic);
    for e in &mut ir.entities {
        e.typed_by_source |= s.deterministic;
        s.fill(&mut e.lineage, &e.provenance);
    }
    for r in &mut ir.relations {
        s.fill(&mut r.lineage, &r.provenance);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lineage(models: &[&str], accepted_by: &str) -> FactLineage {
        FactLineage {
            source_blake3: "h".into(),
            strategy: "s".into(),
            models: models.iter().map(|m| m.to_string()).collect(),
            accepted_by: accepted_by.into(),
            derived_from: None,
        }
    }

    /// A model's check, quote-verified or not, is `ai:` and the first model; a part read
    /// from the source's structure makes a merged fact `source`.
    #[test]
    fn typed_by_follows_who_chose_the_type() {
        let run = TypedBy::Ai("run-model");
        let by = |l: FactLineage| TypedBy::of(Some(&l), run).to_string_json();
        assert_eq!(
            by(lineage(&["gpt", "vision"], "exact_quote_verifier")),
            "ai:gpt"
        );
        assert_eq!(by(lineage(&["gpt"], "vision_model")), "ai:gpt");
        assert_eq!(by(lineage(&[], "model")), "ai:run-model");
        assert_eq!(
            by(lineage(&["deterministic"], "fuzzy_quote_verifier")),
            "source"
        );
        assert_eq!(by(lineage(&["m"], "schema_driven_recovery")), "source");
        let mut merged = lineage(&["gpt"], "model");
        merged.absorb(&lineage(&["deterministic"], "symbolic_parser"));
        assert_eq!(by(merged), "source");
        let mut all_models = lineage(&["gpt"], "model");
        all_models.absorb(&lineage(&["claude"], "exact_quote_verifier"));
        assert_eq!(by(all_models), "ai:gpt");
        let pending = FactLineage::pending(Default::default());
        assert_eq!(
            TypedBy::of(Some(&pending), TypedBy::Source),
            TypedBy::Source
        );
        assert_eq!(TypedBy::of(None, run), run);
    }

    #[test]
    fn a_stamp_agrees_with_the_lineage_it_builds() {
        let ir: OntologyIR = serde_json::from_value(serde_json::json!({
            "meta": {"input_modality": "text", "schema_mode": "auto", "extraction_strategy": "t",
                     "cache_hit": false, "provider": "t", "model_used": "m", "elapsed_ms": 0},
            "schema": {"entity_types": [], "relation_types": []},
            "entities": [], "relations": []
        }))
        .unwrap();
        for (models, deterministic) in [
            (vec!["a".to_string()], false),
            (vec![], false),
            (vec!["a".to_string()], true),
        ] {
            let s = LineageStamp::for_ir(&ir, "h", "s", (models, false), deterministic);
            let built = s.build(&[]);
            assert_eq!(
                s.typed_by(),
                TypedBy::of(Some(&built), TypedBy::of_meta(&ir.meta))
            );
        }
    }

    impl TypedBy<'_> {
        fn to_string_json(self) -> String {
            serde_json::to_value(self)
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        }
    }
}
