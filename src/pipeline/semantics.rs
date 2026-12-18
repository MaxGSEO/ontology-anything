//! Rich semantic representation (events, temporal intervals, state transitions, negation,
//! conditions, exceptions, claimant attribution, uncertainty, causality) and 16
//! domain-specific deterministic extractors (Task 7).

use std::collections::BTreeMap;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::ir::{Entity, Modality, OntologyIR, Provenance, Relation};
use crate::schema::OntologySchema;

/// Polarity of a statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Affirmed,
    Negated,
}

/// Epistemic status distinguishing established facts from attributed claims/hypotheses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicStatus {
    Fact,
    Claim,
    Hypothesis,
    Opinion,
}

/// Uncertainty modality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyModality {
    Certain,
    Probable,
    Possible,
    Speculative,
}

/// Semantic construct category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticKind {
    Event,
    Temporal,
    StateTransition,
    Negation,
    Condition,
    Exception,
    Claim,
    Uncertainty,
    Causality,
}

/// Temporal bounds attached to a semantic statement.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TemporalSpan {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
}

/// State transition (`from_state` -> `to_state`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StateTransitionDetail {
    pub subject: String,
    pub from_state: String,
    pub to_state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<String>,
}

/// Conditional rule (`antecedent` -> `consequent`), with optional exception.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConditionDetail {
    pub antecedent: String,
    pub consequent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception: Option<String>,
}

/// Causal link (`cause` -> `effect`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalityDetail {
    pub cause: String,
    pub effect: String,
    pub polarity: String, // "triggers" | "increases" | "decreases" | "prevents"
}

/// A structured semantic statement preserving event/condition/claim/fact distinctions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SemanticStatement {
    pub id: String,
    pub kind: SemanticKind,
    pub domain: DomainKind,
    pub subject: String,
    pub predicate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    pub polarity: Polarity,
    pub epistemic_status: EpistemicStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimant: Option<String>,
    pub uncertainty: UncertaintyModality,
    pub confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal: Option<TemporalSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_transition: Option<StateTransitionDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<ConditionDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub causality: Option<CausalityDetail>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, Value>,
    pub evidence: String,
}

/// All 16 expanded input domains required by Task 7.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainKind {
    SourceCode,
    Config,
    EventLog,
    TimeSeries,
    Email,
    Dialogue,
    FormulaSpreadsheet,
    ApiSpec,
    DataSpec,
    SpatialData,
    ResearchPaper,
    Experiment,
    Cad,
    Bim,
    UiScreen,
    UserBehavior,
}

impl DomainKind {
    pub const ALL: [DomainKind; 16] = [
        DomainKind::SourceCode,
        DomainKind::Config,
        DomainKind::EventLog,
        DomainKind::TimeSeries,
        DomainKind::Email,
        DomainKind::Dialogue,
        DomainKind::FormulaSpreadsheet,
        DomainKind::ApiSpec,
        DomainKind::DataSpec,
        DomainKind::SpatialData,
        DomainKind::ResearchPaper,
        DomainKind::Experiment,
        DomainKind::Cad,
        DomainKind::Bim,
        DomainKind::UiScreen,
        DomainKind::UserBehavior,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            DomainKind::SourceCode => "source_code",
            DomainKind::Config => "config",
            DomainKind::EventLog => "event_log",
            DomainKind::TimeSeries => "time_series",
            DomainKind::Email => "email",
            DomainKind::Dialogue => "dialogue",
            DomainKind::FormulaSpreadsheet => "formula_spreadsheet",
            DomainKind::ApiSpec => "api_spec",
            DomainKind::DataSpec => "data_spec",
            DomainKind::SpatialData => "spatial_data",
            DomainKind::ResearchPaper => "research_paper",
            DomainKind::Experiment => "experiment",
            DomainKind::Cad => "cad",
            DomainKind::Bim => "bim",
            DomainKind::UiScreen => "ui_screen",
            DomainKind::UserBehavior => "user_behavior",
        }
    }
}

/// Output of domain-specific semantic extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticExtraction {
    pub domain: DomainKind,
    pub statements: Vec<SemanticStatement>,
    pub entities: Vec<Entity>,
    pub relations: Vec<Relation>,
}

fn make_stmt(
    idx: &mut usize,
    domain: DomainKind,
    kind: SemanticKind,
    subject: impl Into<String>,
    predicate: impl Into<String>,
    object: Option<String>,
    evidence: impl Into<String>,
) -> SemanticStatement {
    *idx += 1;
    SemanticStatement {
        id: format!("{}_s{}", domain.as_str(), *idx),
        kind,
        domain,
        subject: subject.into(),
        predicate: predicate.into(),
        object,
        polarity: Polarity::Affirmed,
        epistemic_status: EpistemicStatus::Fact,
        claimant: None,
        uncertainty: UncertaintyModality::Certain,
        confidence: 0.95,
        temporal: None,
        state_transition: None,
        condition: None,
        causality: None,
        attributes: BTreeMap::new(),
        evidence: evidence.into(),
    }
}

fn detect_uncertainty(text: &str) -> (UncertaintyModality, f32) {
    let l = text.to_lowercase();
    if l.contains("might") || l.contains("may ") || l.contains("possibly") || l.contains("suggests")
    {
        (UncertaintyModality::Possible, 0.55)
    } else if l.contains("likely") || l.contains("probably") || l.contains("expected") {
        (UncertaintyModality::Probable, 0.75)
    } else if l.contains("hypothesis") || l.contains("speculat") || l.contains("rumor") {
        (UncertaintyModality::Speculative, 0.35)
    } else {
        (UncertaintyModality::Certain, 0.95)
    }
}

fn detect_polarity(text: &str) -> Polarity {
    let l = format!(" {} ", text.to_lowercase());
    if l.contains(" not ")
        || l.contains(" never ")
        || l.contains(" no longer ")
        || l.contains(" disabled")
        || l.contains("false")
        || l.contains(" denied")
        || l.contains("않")
    {
        Polarity::Negated
    } else {
        Polarity::Affirmed
    }
}

/// Extracts domain-specific semantic statements, entities, and relations from any of the
/// 16 supported input domains deterministically (0 AI calls).
pub fn extract_domain_semantics(domain: DomainKind, input: &str) -> SemanticExtraction {
    let mut statements = Vec::new();
    let mut idx = 0usize;

    match domain {
        DomainKind::SourceCode => {
            let fn_re = Regex::new(
                r"(?m)^\s*(?:pub\s+)?(?:async\s+)?(?:fn|def|function)\s+([A-Za-z_][A-Za-z0-9_]*)",
            )
            .unwrap();
            let if_re = Regex::new(r"(?m)if\s+(.+?)\s*(?:\{|:)\s*(.+)").unwrap();
            let err_re = Regex::new(r"(?m)(?:return\s+Err|throw|raise)\s*\(([^)]+)\)").unwrap();
            for cap in fn_re.captures_iter(input) {
                let name = cap[1].to_string();
                statements.push(make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Event,
                    name,
                    "defines_function",
                    None,
                    cap[0].trim(),
                ));
            }
            for cap in if_re.captures_iter(input) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Condition,
                    "code_guard",
                    "guarded_by",
                    Some(cap[2].trim().to_string()),
                    cap[0].trim(),
                );
                st.condition = Some(ConditionDetail {
                    antecedent: cap[1].trim().to_string(),
                    consequent: cap[2].trim().to_string(),
                    exception: None,
                });
                statements.push(st);
            }
            for cap in err_re.captures_iter(input) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Exception,
                    "error_path",
                    "raises_exception",
                    Some(cap[1].trim().to_string()),
                    cap[0].trim(),
                );
                st.polarity = Polarity::Negated;
                statements.push(st);
            }
        }
        DomainKind::Config => {
            for line in input.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = t.split_once('=').or_else(|| t.split_once(':')) {
                    let key = k.trim().to_string();
                    let val = v.trim().trim_matches('"').to_string();
                    let pol = detect_polarity(&val);
                    let kind = if pol == Polarity::Negated {
                        SemanticKind::Negation
                    } else if key.contains("unless") || key.contains("except") {
                        SemanticKind::Exception
                    } else {
                        SemanticKind::Condition
                    };
                    let mut st =
                        make_stmt(&mut idx, domain, kind, key, "configured_to", Some(val), t);
                    st.polarity = pol;
                    statements.push(st);
                }
            }
        }
        DomainKind::EventLog => {
            let log_re = Regex::new(
                r"(?m)^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}Z?)\s+(\w+)\s+(\S+)\s+(.+)$",
            )
            .unwrap();
            let trans_re = Regex::new(r"([A-Za-z_]+)\s*->\s*([A-Za-z_]+)").unwrap();
            for cap in log_re.captures_iter(input) {
                let ts = cap[1].to_string();
                let level = cap[2].to_string();
                let svc = cap[3].to_string();
                let msg = cap[4].to_string();
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    if trans_re.is_match(&msg) {
                        SemanticKind::StateTransition
                    } else if msg.to_lowercase().contains("caused by") {
                        SemanticKind::Causality
                    } else {
                        SemanticKind::Event
                    },
                    svc.clone(),
                    format!("log_{}", level.to_lowercase()),
                    Some(msg.clone()),
                    cap[0].trim(),
                );
                st.temporal = Some(TemporalSpan {
                    at: Some(ts),
                    ..Default::default()
                });
                if let Some(tc) = trans_re.captures(&msg) {
                    st.state_transition = Some(StateTransitionDetail {
                        subject: svc,
                        from_state: tc[1].to_string(),
                        to_state: tc[2].to_string(),
                        trigger: Some(level),
                    });
                }
                if let Some((eff, cause)) = msg.split_once("caused by") {
                    st.causality = Some(CausalityDetail {
                        cause: cause.trim().to_string(),
                        effect: eff.trim().to_string(),
                        polarity: "triggers".into(),
                    });
                }
                statements.push(st);
            }
        }
        DomainKind::TimeSeries => {
            let mut series: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
            for line in input.lines().skip(1) {
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                if parts.len() >= 3 {
                    if let Ok(val) = parts[2].parse::<f64>() {
                        series
                            .entry(parts[1].to_string())
                            .or_default()
                            .push((parts[0].to_string(), val));
                    }
                }
            }
            for (metric, pts) in series {
                if pts.len() >= 2 {
                    let first = &pts[0];
                    let last = &pts[pts.len() - 1];
                    let mean = pts.iter().map(|(_, v)| *v).sum::<f64>() / pts.len() as f64;
                    let trend = if last.1 > first.1 {
                        "increasing"
                    } else if last.1 < first.1 {
                        "decreasing"
                    } else {
                        "flat"
                    };
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        SemanticKind::Temporal,
                        metric.clone(),
                        "time_series_trend",
                        Some(trend.into()),
                        format!(
                            "{metric}: {} ({}) -> {} ({})",
                            first.0, first.1, last.0, last.1
                        ),
                    );
                    st.temporal = Some(TemporalSpan {
                        valid_from: Some(first.0.clone()),
                        valid_until: Some(last.0.clone()),
                        at: None,
                    });
                    st.attributes.insert("mean".into(), json!(mean));
                    statements.push(st);
                    for (ts, v) in &pts {
                        if (*v - mean).abs() > mean.abs() * 0.5 && mean.abs() > 0.0 {
                            let mut an = make_stmt(
                                &mut idx,
                                domain,
                                SemanticKind::Event,
                                metric.clone(),
                                "anomaly_spike",
                                Some(format!("{v}")),
                                format!("{metric} spike {v} at {ts} (mean {mean:.2})"),
                            );
                            an.temporal = Some(TemporalSpan {
                                at: Some(ts.clone()),
                                ..Default::default()
                            });
                            statements.push(an);
                        }
                    }
                }
            }
        }
        DomainKind::Email => {
            let mut sender = String::from("unknown_sender");
            let mut date: Option<String> = None;
            for line in input.lines() {
                let t = line.trim();
                if let Some(v) = t.strip_prefix("From:") {
                    sender = v.trim().to_string();
                } else if let Some(v) = t.strip_prefix("Date:") {
                    date = Some(v.trim().to_string());
                } else if t.to_lowercase().contains("if ") || t.to_lowercase().contains("unless ") {
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        SemanticKind::Condition,
                        sender.clone(),
                        "states_condition",
                        Some(t.to_string()),
                        t,
                    );
                    st.epistemic_status = EpistemicStatus::Claim;
                    st.claimant = Some(sender.clone());
                    st.temporal = date.clone().map(|d| TemporalSpan {
                        at: Some(d),
                        ..Default::default()
                    });
                    st.condition = Some(ConditionDetail {
                        antecedent: t.to_string(),
                        consequent: "email_commitment".into(),
                        exception: t.to_lowercase().contains("unless").then(|| t.to_string()),
                    });
                    statements.push(st);
                } else if !t.is_empty() && !t.contains(':') {
                    let (unc, conf) = detect_uncertainty(t);
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        SemanticKind::Claim,
                        sender.clone(),
                        "asserts",
                        Some(t.to_string()),
                        t,
                    );
                    st.epistemic_status = EpistemicStatus::Claim;
                    st.claimant = Some(sender.clone());
                    st.polarity = detect_polarity(t);
                    st.uncertainty = unc;
                    st.confidence = conf;
                    statements.push(st);
                }
            }
        }
        DomainKind::Dialogue => {
            for line in input.lines() {
                let t = line.trim();
                if let Some((speaker, utterance)) = t.split_once(':') {
                    let sp = speaker.trim().to_string();
                    let utt = utterance.trim();
                    if utt.is_empty() {
                        continue;
                    }
                    let pol = detect_polarity(utt);
                    let (unc, conf) = detect_uncertainty(utt);
                    let kind = if pol == Polarity::Negated {
                        SemanticKind::Negation
                    } else if unc != UncertaintyModality::Certain {
                        SemanticKind::Uncertainty
                    } else {
                        SemanticKind::Claim
                    };
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        kind,
                        sp.clone(),
                        "uttered_claim",
                        Some(utt.to_string()),
                        t,
                    );
                    st.epistemic_status = EpistemicStatus::Claim;
                    st.claimant = Some(sp);
                    st.polarity = pol;
                    st.uncertainty = unc;
                    st.confidence = conf;
                    statements.push(st);
                }
            }
        }
        DomainKind::FormulaSpreadsheet => {
            let cell_re = Regex::new(r"([A-Z]+[0-9]+)\s*=\s*(.+)").unwrap();
            let ref_re = Regex::new(r"\b([A-Z]+[0-9]+)\b").unwrap();
            for line in input.lines() {
                if let Some(cap) = cell_re.captures(line) {
                    let cell = cap[1].to_string();
                    let expr = cap[2].trim().to_string();
                    let refs: Vec<String> = ref_re
                        .captures_iter(&expr)
                        .map(|c| c[1].to_string())
                        .collect();
                    let is_cond = expr.to_uppercase().contains("IF(");
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        if is_cond {
                            SemanticKind::Condition
                        } else {
                            SemanticKind::Causality
                        },
                        cell.clone(),
                        "formula_computes",
                        Some(expr.clone()),
                        line.trim(),
                    );
                    st.attributes.insert("depends_on_cells".into(), json!(refs));
                    if is_cond {
                        st.condition = Some(ConditionDetail {
                            antecedent: expr.clone(),
                            consequent: cell.clone(),
                            exception: None,
                        });
                    } else if !refs.is_empty() {
                        st.causality = Some(CausalityDetail {
                            cause: refs.join(", "),
                            effect: cell,
                            polarity: "triggers".into(),
                        });
                    }
                    statements.push(st);
                }
            }
        }
        DomainKind::ApiSpec => {
            let ep_re = Regex::new(r"(?m)(GET|POST|PUT|PATCH|DELETE)\s+(/\S+)").unwrap();
            for cap in ep_re.captures_iter(input) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Event,
                    format!("{} {}", &cap[1], &cap[2]),
                    "exposes_endpoint",
                    Some(cap[2].to_string()),
                    cap[0].trim(),
                );
                if input.contains("401") || input.contains("auth") {
                    st.condition = Some(ConditionDetail {
                        antecedent: "authenticated_request".into(),
                        consequent: format!("{} {} -> 200", &cap[1], &cap[2]),
                        exception: Some("unauthenticated -> 401".into()),
                    });
                }
                statements.push(st);
            }
        }
        DomainKind::DataSpec => {
            for line in input.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if t.to_lowercase().contains("retention") || t.to_lowercase().contains("ttl") {
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        SemanticKind::Temporal,
                        "dataset_policy",
                        "retention_rule",
                        Some(t.to_string()),
                        t,
                    );
                    st.temporal = Some(TemporalSpan {
                        valid_until: Some(t.to_string()),
                        ..Default::default()
                    });
                    statements.push(st);
                } else if t.contains(':') {
                    let (col, spec) = t.split_once(':').unwrap();
                    statements.push(make_stmt(
                        &mut idx,
                        domain,
                        SemanticKind::Condition,
                        col.trim(),
                        "schema_constraint",
                        Some(spec.trim().to_string()),
                        t,
                    ));
                }
            }
        }
        DomainKind::SpatialData => {
            let coord_re = Regex::new(r"(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)").unwrap();
            for line in input.lines() {
                let t = line.trim();
                if let Some(cap) = coord_re.captures(t) {
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        SemanticKind::Event,
                        "spatial_feature",
                        "located_at_coordinates",
                        Some(format!("{},{}", &cap[1], &cap[2])),
                        t,
                    );
                    st.attributes.insert("lat".into(), json!(&cap[1]));
                    st.attributes.insert("lon".into(), json!(&cap[2]));
                    if t.to_lowercase().contains("within") || t.to_lowercase().contains("contains")
                    {
                        st.attributes
                            .insert("spatial_relation".into(), json!("containment"));
                    }
                    statements.push(st);
                }
            }
        }
        DomainKind::ResearchPaper => {
            for sent in input.split('.').map(str::trim).filter(|s| !s.is_empty()) {
                let (unc, conf) = detect_uncertainty(sent);
                let is_claim = sent.to_lowercase().contains("we hypothesize")
                    || sent.to_lowercase().contains("we propose")
                    || sent.to_lowercase().contains("suggests")
                    || unc != UncertaintyModality::Certain;
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    if is_claim {
                        SemanticKind::Claim
                    } else {
                        SemanticKind::Event
                    },
                    "paper_authors",
                    if is_claim {
                        "hypothesizes"
                    } else {
                        "reports_finding"
                    },
                    Some(sent.to_string()),
                    sent,
                );
                st.epistemic_status = if is_claim {
                    EpistemicStatus::Hypothesis
                } else {
                    EpistemicStatus::Fact
                };
                st.claimant = Some("paper_authors".into());
                st.uncertainty = unc;
                st.confidence = conf;
                st.polarity = detect_polarity(sent);
                statements.push(st);
            }
        }
        DomainKind::Experiment => {
            let p_re = Regex::new(r"p\s*[<=>]\s*(0\.\d+)").unwrap();
            for line in input.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Causality,
                    "treatment",
                    "affects_outcome",
                    Some(line.to_string()),
                    line,
                );
                if let Some(cap) = p_re.captures(line) {
                    let pval: f64 = cap[1].parse().unwrap_or(1.0);
                    st.attributes.insert("p_value".into(), json!(pval));
                    st.uncertainty = if pval < 0.05 {
                        UncertaintyModality::Certain
                    } else {
                        UncertaintyModality::Possible
                    };
                    st.confidence = if pval < 0.05 { 0.95 } else { 0.45 };
                }
                if let Some((c, e)) = line.split_once("->") {
                    st.causality = Some(CausalityDetail {
                        cause: c.trim().to_string(),
                        effect: e.trim().to_string(),
                        polarity: if line.to_lowercase().contains("reduc")
                            || line.to_lowercase().contains("decreas")
                        {
                            "decreases".into()
                        } else {
                            "increases".into()
                        },
                    });
                }
                statements.push(st);
            }
        }
        DomainKind::Cad => {
            let tol_re =
                Regex::new(r"([A-Za-z0-9_-]+)\s*:\s*([0-9.]+)\s*(mm|cm|in)\s*\+/-\s*([0-9.]+)")
                    .unwrap();
            for cap in tol_re.captures_iter(input) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Condition,
                    cap[1].to_string(),
                    "dimensional_tolerance",
                    Some(format!("{} {} +/- {}", &cap[2], &cap[3], &cap[4])),
                    cap[0].trim(),
                );
                st.attributes.insert("nominal".into(), json!(&cap[2]));
                st.attributes.insert("unit".into(), json!(&cap[3]));
                st.attributes.insert("tolerance".into(), json!(&cap[4]));
                statements.push(st);
            }
        }
        DomainKind::Bim => {
            let ifc_re = Regex::new(r"(?m)(Ifc[A-Za-z0-9]+)\s*\(([^)]+)\)").unwrap();
            for cap in ifc_re.captures_iter(input) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::Condition,
                    cap[1].to_string(),
                    "bim_element_spec",
                    Some(cap[2].trim().to_string()),
                    cap[0].trim(),
                );
                if cap[2].to_lowercase().contains("fire") {
                    st.attributes
                        .insert("compliance".into(), json!("fire_rating"));
                }
                statements.push(st);
            }
        }
        DomainKind::UiScreen => {
            let ui_re = Regex::new(
                r"(?m)on\s+([A-Za-z0-9_]+)\s*:\s*([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)",
            )
            .unwrap();
            for cap in ui_re.captures_iter(input) {
                let mut st = make_stmt(
                    &mut idx,
                    domain,
                    SemanticKind::StateTransition,
                    "ui_screen",
                    "ui_transition",
                    Some(cap[3].to_string()),
                    cap[0].trim(),
                );
                st.state_transition = Some(StateTransitionDetail {
                    subject: "ui_screen".into(),
                    from_state: cap[2].to_string(),
                    to_state: cap[3].to_string(),
                    trigger: Some(cap[1].to_string()),
                });
                statements.push(st);
            }
        }
        DomainKind::UserBehavior => {
            let mut prev_step: Option<String> = None;
            for line in input.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let parts: Vec<&str> = line.split('|').map(str::trim).collect();
                if parts.len() >= 3 {
                    let user = parts[0].to_string();
                    let ts = parts[1].to_string();
                    let action = parts[2].to_string();
                    let mut st = make_stmt(
                        &mut idx,
                        domain,
                        if prev_step.is_some() {
                            SemanticKind::StateTransition
                        } else {
                            SemanticKind::Event
                        },
                        user.clone(),
                        "user_action",
                        Some(action.clone()),
                        line,
                    );
                    st.temporal = Some(TemporalSpan {
                        at: Some(ts),
                        ..Default::default()
                    });
                    if let Some(prev) = prev_step.take() {
                        st.state_transition = Some(StateTransitionDetail {
                            subject: user,
                            from_state: prev,
                            to_state: action.clone(),
                            trigger: Some("user_interaction".into()),
                        });
                    }
                    prev_step = Some(action);
                    statements.push(st);
                }
            }
        }
    }

    // Project statements into standard IR entities and relations so downstream serializers work.
    let mut entities = Vec::new();
    let mut relations = Vec::new();
    for (i, st) in statements.iter().enumerate() {
        let sid = format!("sem_e_{i}_s");
        let mut s_props = BTreeMap::new();
        s_props.insert("name".into(), json!(st.subject));
        s_props.insert("domain".into(), json!(st.domain.as_str()));
        s_props.insert("epistemic_status".into(), json!(st.epistemic_status));
        let mut prov = Provenance::empty(Modality::Text);
        prov.evidence = Some(st.evidence.clone());
        prov.verified = Some(true);
        entities.push(Entity {
            typed_by_source: false,
            id: sid.clone(),
            entity_type: format!("{:?}", st.kind),
            properties: s_props,
            aliases: Vec::new(),
            provenance: vec![prov.clone()],
            confidence: Some(st.confidence),
            lineage: None,
            status: None,
            retracted_reason: None,
        });
        if let Some(ref obj) = st.object {
            let oid = format!("sem_e_{i}_o");
            let mut o_props = BTreeMap::new();
            o_props.insert("name".into(), json!(obj));
            entities.push(Entity {
                typed_by_source: false,
                id: oid.clone(),
                entity_type: "SemanticTarget".into(),
                properties: o_props,
                aliases: Vec::new(),
                provenance: vec![prov.clone()],
                confidence: Some(st.confidence),
                lineage: None,
                status: None,
                retracted_reason: None,
            });
            let mut r_props = BTreeMap::new();
            r_props.insert("polarity".into(), json!(st.polarity));
            r_props.insert("epistemic_status".into(), json!(st.epistemic_status));
            r_props.insert("uncertainty".into(), json!(st.uncertainty));
            if let Some(ref cl) = st.claimant {
                r_props.insert("claimant".into(), json!(cl));
            }
            if let Some(ref t) = st.temporal {
                if let Some(ref vf) = t.valid_from {
                    r_props.insert("valid_from".into(), json!(vf));
                }
                if let Some(ref vu) = t.valid_until {
                    r_props.insert("valid_until".into(), json!(vu));
                }
                if let Some(ref at) = t.at {
                    r_props.insert("at".into(), json!(at));
                }
            }
            relations.push(Relation {
                roles: Default::default(),
                id: format!("sem_r_{i}"),
                relation_type: st.predicate.clone(),
                source_id: sid,
                target_id: oid,
                properties: r_props,
                provenance: vec![prov],
                confidence: Some(st.confidence),
                lineage: None,
                status: None,
                retracted_reason: None,
            });
        }
    }

    SemanticExtraction {
        domain,
        statements,
        entities,
        relations,
    }
}

/// Converts a [`SemanticExtraction`] into a minimal [`OntologyIR`] for serialization tests.
pub fn to_ir(ex: &SemanticExtraction) -> OntologyIR {
    OntologyIR {
        meta: crate::ir::ExtractionMeta {
            source_encoding: None,
            source_encoding_method: None,
            entity_typing: None,
            schema_derived_from: None,
            schema_not_exported: None,
            schema_contradictions: Vec::new(),
            property_rule_added: Vec::new(),
            input_modality: Modality::Text,
            schema_mode: crate::schema::SchemaMode::Auto,
            extraction_strategy: "semantic_domain_v1".into(),
            provider: "deterministic".into(),
            model_used: "deterministic".into(),
            cache_hit: false,
            elapsed_ms: 0,
            tokens_in: None,
            tokens_out: None,
            cost_usd: Some(0.0),
            ai_calls: Some(0),
            route: Some("deterministic".into()),
            warnings: Vec::new(),
            partial: false,
            source_blake3: None,
            source_tags: Default::default(),
            verifier: None,
        },
        schema: OntologySchema::default(),
        entities: ex.entities.clone(),
        relations: ex.relations.clone(),
        proposed_extensions: Default::default(),
        held: Vec::new(),
        passages: Vec::new(),
        glossary: Vec::new(),
        source: Default::default(),
    }
}
