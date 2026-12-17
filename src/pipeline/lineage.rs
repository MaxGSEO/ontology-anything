//! Per-fact lineage: which file, algorithm, models and check each fact comes from.
//! Stamped by the engine on each document part right after its strategy ran, so a fact
//! read from a chart image names the vision model and a table row the symbolic parser.

use crate::ir::{FactLineage, Modality, OntologyIR, Provenance};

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
        s.fill(&mut e.lineage, &e.provenance);
    }
    for r in &mut ir.relations {
        s.fill(&mut r.lineage, &r.provenance);
    }
}
