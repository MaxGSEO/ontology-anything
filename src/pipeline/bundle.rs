//! Multi-file request reconciliation, homonym protection, cross-file conflict detection,
//! and reversible entity splitting (Task 6).
//!
//! Stateless per-request: compares identifiers, amounts, units, periods, and conflicting
//! evidence across multiple files uploaded together (contracts, transactions, meeting
//! notes, org charts, product catalogs) while preserving every pre-merge ID and provenance
//! record so any mistaken merge can be cleanly split back to its original members.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ir::{Entity, Provenance, Relation};

/// One file inside a multi-file extraction request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleFile {
    pub file_name: String,
    /// e.g. `"contract"`, `"transactions"`, `"meeting_notes"`, `"org_chart"`, `"product_catalog"`
    pub domain: String,
    pub entities: Vec<Entity>,
    pub relations: Vec<Relation>,
}

/// Snapshot of an entity before cross-file merging, kept for auditability and reversible splitting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PreMergeMember {
    pub original_id: String,
    pub source_file: String,
    pub entity_type: String,
    pub properties: BTreeMap<String, Value>,
    pub provenance: Vec<Provenance>,
}

/// A cross-file entity that retains all pre-merge member snapshots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleEntity {
    pub id: String,
    pub entity_type: String,
    pub properties: BTreeMap<String, Value>,
    pub provenance: Vec<Provenance>,
    pub pre_merge_members: Vec<PreMergeMember>,
}

/// A claim from one file about a specific field on an entity.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileClaim {
    pub source_file: String,
    pub original_id: String,
    pub value: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

/// Category of cross-file disagreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossFileConflictKind {
    IdentifierMismatch,
    AmountMismatch,
    UnitMismatch,
    PeriodMismatch,
    AttributeConflict,
}

/// One detected cross-file conflict with all competing file claims.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CrossFileConflict {
    pub entity_id: String,
    pub entity_name: String,
    pub field: String,
    pub kind: CrossFileConflictKind,
    pub claims: Vec<FileClaim>,
}

/// Record explaining why two same-named entities were kept separate (homonym guard).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HomonymSeparation {
    pub entity_type: String,
    pub shared_name: String,
    pub distinguishing_field: String,
    pub left_file: String,
    pub left_value: String,
    pub right_file: String,
    pub right_value: String,
}

/// Full result of reconciling a multi-file request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BundleReconciliation {
    pub entities: Vec<BundleEntity>,
    pub relations: Vec<Relation>,
    pub conflicts: Vec<CrossFileConflict>,
    pub homonym_separations: Vec<HomonymSeparation>,
    /// Mapping from `(source_file, original_id)` -> reconciled `BundleEntity.id`.
    pub id_map: HashMap<(String, String), String>,
}

/// Pairwise merge quality metrics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct MergeAccuracy {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

/// Strong identifier keys that uniquely identify an entity when present on both sides.
const STRONG_ID_KEYS: &[&str] = &[
    "employee_id",
    "contract_id",
    "sku",
    "product_id",
    "account_id",
    "invoice_id",
    "email",
    "tax_id",
    "ssn",
    "order_id",
];

/// Contextual disambiguators that prevent homonym over-merging when they conflict.
const DISAMBIGUATOR_KEYS: &[&str] = &[
    "employee_id",
    "email",
    "department",
    "birth_date",
    "phone",
    "tax_id",
    "sku",
    "location",
    "office",
];

const AMOUNT_KEYS: &[&str] = &["amount", "price", "total", "budget", "fee", "cost", "value"];
const UNIT_KEYS: &[&str] = &["currency", "unit", "uom"];
const PERIOD_KEYS: &[&str] = &[
    "period",
    "start_date",
    "end_date",
    "valid_from",
    "valid_until",
    "effective_date",
    "due_date",
];

fn norm_str(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn val_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

fn parse_numeric(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s
            .trim()
            .replace([',', '$', '€', '₩', '£'], "")
            .parse::<f64>()
            .ok(),
        _ => None,
    }
}

fn values_equal(field: &str, a: &Value, b: &Value) -> bool {
    if AMOUNT_KEYS.contains(&field) {
        if let (Some(na), Some(nb)) = (parse_numeric(a), parse_numeric(b)) {
            return (na - nb).abs() < 1e-6;
        }
    }
    norm_str(&val_str(a)) == norm_str(&val_str(b))
}

fn classify_conflict(field: &str) -> CrossFileConflictKind {
    if STRONG_ID_KEYS.contains(&field) {
        CrossFileConflictKind::IdentifierMismatch
    } else if AMOUNT_KEYS.contains(&field) {
        CrossFileConflictKind::AmountMismatch
    } else if UNIT_KEYS.contains(&field) {
        CrossFileConflictKind::UnitMismatch
    } else if PERIOD_KEYS.contains(&field) {
        CrossFileConflictKind::PeriodMismatch
    } else {
        CrossFileConflictKind::AttributeConflict
    }
}

/// Checks if two entities share a strong identifier.
fn matching_strong_id(a: &Entity, b: &Entity) -> Option<String> {
    for &k in STRONG_ID_KEYS {
        if let (Some(va), Some(vb)) = (a.properties.get(k), b.properties.get(k)) {
            let sa = norm_str(&val_str(va));
            let sb = norm_str(&val_str(vb));
            if !sa.is_empty() && sa == sb {
                return Some(k.to_string());
            }
        }
    }
    None
}

/// Returns `Some((field, left_val, right_val))` when two same-named entities have a
/// conflicting disambiguator proving they are distinct homonyms (e.g., two different people
/// named "Alex Chen" in Finance vs Legal or with different `employee_id`).
fn homonym_conflict(a: &Entity, b: &Entity) -> Option<(String, String, String)> {
    for &k in DISAMBIGUATOR_KEYS {
        if let (Some(va), Some(vb)) = (a.properties.get(k), b.properties.get(k)) {
            let sa = val_str(va);
            let sb = val_str(vb);
            if !sa.is_empty() && !sb.is_empty() && norm_str(&sa) != norm_str(&sb) {
                return Some((k.to_string(), sa, sb));
            }
        }
    }
    None
}

/// Reconciles entities and relations across multiple files in one request.
pub fn reconcile_bundle(files: &[BundleFile]) -> BundleReconciliation {
    let mut out = BundleReconciliation::default();
    let mut next_ent_id = 1usize;

    // Flatten members with file names attached to provenance.
    let mut members: Vec<(String, Entity)> = Vec::new();
    for f in files {
        for e in &f.entities {
            let mut copy = e.clone();
            for p in &mut copy.provenance {
                if p.doc.file.is_none() {
                    p.doc.file = Some(f.file_name.clone());
                }
            }
            members.push((f.file_name.clone(), copy));
        }
    }

    // Greedy clustering with strong-ID priority and homonym protection.
    for (file_name, ent) in members {
        let ent_name = ent.display_name().unwrap_or_default();
        let ent_name_norm = norm_str(&ent_name);

        let mut matched_idx: Option<usize> = None;
        for (idx, existing) in out.entities.iter().enumerate() {
            if !existing.entity_type.eq_ignore_ascii_case(&ent.entity_type) {
                continue;
            }
            // Synthesize a temporary Entity view of `existing` for comparison.
            let ex_view = Entity {
                typed_by_source: false,
                id: existing.id.clone(),
                entity_type: existing.entity_type.clone(),
                properties: existing.properties.clone(),
                aliases: Vec::new(),
                provenance: existing.provenance.clone(),
                confidence: None,
                lineage: None,
                status: None,
                retracted_reason: None,
            };

            if matching_strong_id(&ex_view, &ent).is_some() {
                matched_idx = Some(idx);
                break;
            }

            let ex_name_norm = ex_view
                .display_name()
                .map(|s| norm_str(&s))
                .unwrap_or_default();
            if !ent_name_norm.is_empty() && ent_name_norm == ex_name_norm {
                if let Some((field, lv, rv)) = homonym_conflict(&ex_view, &ent) {
                    let left_file = existing
                        .pre_merge_members
                        .first()
                        .map(|m| m.source_file.clone())
                        .unwrap_or_default();
                    out.homonym_separations.push(HomonymSeparation {
                        entity_type: ent.entity_type.clone(),
                        shared_name: ent_name.clone(),
                        distinguishing_field: field,
                        left_file,
                        left_value: lv,
                        right_file: file_name.clone(),
                        right_value: rv,
                    });
                    continue;
                }
                matched_idx = Some(idx);
                break;
            }
        }

        let member = PreMergeMember {
            original_id: ent.id.clone(),
            source_file: file_name.clone(),
            entity_type: ent.entity_type.clone(),
            properties: ent.properties.clone(),
            provenance: ent.provenance.clone(),
        };

        if let Some(idx) = matched_idx {
            let target = &mut out.entities[idx];
            let target_id = target.id.clone();
            out.id_map
                .insert((file_name.clone(), ent.id.clone()), target_id);
            for (k, v) in &ent.properties {
                target
                    .properties
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            target.provenance.extend(ent.provenance.clone());
            target.pre_merge_members.push(member);
        } else {
            let new_id = format!("bundle_ent_{next_ent_id}");
            next_ent_id += 1;
            out.id_map
                .insert((file_name.clone(), ent.id.clone()), new_id.clone());
            out.entities.push(BundleEntity {
                id: new_id,
                entity_type: ent.entity_type.clone(),
                properties: ent.properties.clone(),
                provenance: ent.provenance.clone(),
                pre_merge_members: vec![member],
            });
        }
    }

    // Detect cross-file conflicts across pre-merge members of every merged entity.
    for be in &out.entities {
        if be.pre_merge_members.len() < 2 {
            continue;
        }
        let mut all_keys: HashSet<&str> = HashSet::new();
        for m in &be.pre_merge_members {
            for k in m.properties.keys() {
                if k != "name" {
                    all_keys.insert(k.as_str());
                }
            }
        }
        let ent_name = be
            .properties
            .get("name")
            .map(val_str)
            .unwrap_or_else(|| be.id.clone());
        let mut sorted_keys: Vec<&str> = all_keys.into_iter().collect();
        sorted_keys.sort();
        for key in sorted_keys {
            let mut claims: Vec<FileClaim> = Vec::new();
            for m in &be.pre_merge_members {
                if let Some(v) = m.properties.get(key) {
                    claims.push(FileClaim {
                        source_file: m.source_file.clone(),
                        original_id: m.original_id.clone(),
                        value: v.clone(),
                        evidence: m.provenance.iter().find_map(|p| p.evidence.clone()),
                    });
                }
            }
            if claims.len() >= 2 {
                let first = &claims[0].value;
                if claims
                    .iter()
                    .skip(1)
                    .any(|c| !values_equal(key, first, &c.value))
                {
                    out.conflicts.push(CrossFileConflict {
                        entity_id: be.id.clone(),
                        entity_name: ent_name.clone(),
                        field: key.to_string(),
                        kind: classify_conflict(key),
                        claims,
                    });
                }
            }
        }
    }

    // Remap relations using `(file_name, original_id)` -> reconciled `BundleEntity.id`.
    for f in files {
        for r in &f.relations {
            let sid = out
                .id_map
                .get(&(f.file_name.clone(), r.source_id.clone()))
                .cloned()
                .unwrap_or_else(|| r.source_id.clone());
            let tid = out
                .id_map
                .get(&(f.file_name.clone(), r.target_id.clone()))
                .cloned()
                .unwrap_or_else(|| r.target_id.clone());
            let mut rc = r.clone();
            rc.source_id = sid;
            rc.target_id = tid;
            for p in &mut rc.provenance {
                if p.doc.file.is_none() {
                    p.doc.file = Some(f.file_name.clone());
                }
            }
            out.relations.push(rc);
        }
    }

    out
}

/// Splits a mistakenly merged [`BundleEntity`] back into separate entities using its
/// preserved `pre_merge_members` (original IDs, properties, and file-scoped provenance).
/// Returns the restored entities (one per pre-merge member).
pub fn split_merged_entity(
    bundle: &mut BundleReconciliation,
    merged_entity_id: &str,
) -> Option<Vec<BundleEntity>> {
    let pos = bundle
        .entities
        .iter()
        .position(|e| e.id == merged_entity_id)?;
    let merged = bundle.entities.remove(pos);
    let mut restored = Vec::with_capacity(merged.pre_merge_members.len());
    for m in merged.pre_merge_members {
        let restored_id = format!("{}::{}", m.source_file, m.original_id);
        bundle.id_map.insert(
            (m.source_file.clone(), m.original_id.clone()),
            restored_id.clone(),
        );
        restored.push(BundleEntity {
            id: restored_id,
            entity_type: m.entity_type.clone(),
            properties: m.properties.clone(),
            provenance: m.provenance.clone(),
            pre_merge_members: vec![m],
        });
    }
    // Remap any relation referencing `merged_entity_id` back to the file that authored it.
    for r in &mut bundle.relations {
        let r_file = r.provenance.iter().find_map(|p| p.doc.file.as_deref());
        if r.source_id == merged_entity_id {
            if let Some(target) = restored
                .iter()
                .find(|e| r_file.is_some_and(|rf| e.pre_merge_members[0].source_file == rf))
            {
                r.source_id = target.id.clone();
            }
        }
        if r.target_id == merged_entity_id {
            if let Some(target) = restored
                .iter()
                .find(|e| r_file.is_some_and(|rf| e.pre_merge_members[0].source_file == rf))
            {
                r.target_id = target.id.clone();
            }
        }
    }
    bundle.entities.extend(restored.clone());
    Some(restored)
}

/// Evaluates pairwise merge precision, recall, and F1 of `bundle` against gold clusters
/// (where each cluster is a list of `(source_file, original_id)` pairs that truly refer
/// to the same real-world entity).
pub fn evaluate_merge_accuracy(
    bundle: &BundleReconciliation,
    gold_clusters: &[Vec<(String, String)>],
) -> MergeAccuracy {
    let pairs_of =
        |clusters: &[Vec<(String, String)>]| -> HashSet<((String, String), (String, String))> {
            let mut set = HashSet::new();
            for c in clusters {
                for i in 0..c.len() {
                    for j in (i + 1)..c.len() {
                        let (a, b) = if c[i] <= c[j] {
                            (c[i].clone(), c[j].clone())
                        } else {
                            (c[j].clone(), c[i].clone())
                        };
                        set.insert((a, b));
                    }
                }
            }
            set
        };
    let pred_clusters: Vec<Vec<(String, String)>> = bundle
        .entities
        .iter()
        .map(|e| {
            e.pre_merge_members
                .iter()
                .map(|m| (m.source_file.clone(), m.original_id.clone()))
                .collect()
        })
        .collect();
    let pred = pairs_of(&pred_clusters);
    let gold = pairs_of(gold_clusters);
    let tp = pred.intersection(&gold).count();
    let fp = pred.difference(&gold).count();
    let fn_ = gold.difference(&pred).count();
    let precision = if tp + fp == 0 {
        1.0
    } else {
        tp as f64 / (tp + fp) as f64
    };
    let recall = if tp + fn_ == 0 {
        1.0
    } else {
        tp as f64 / (tp + fn_) as f64
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    MergeAccuracy {
        tp,
        fp,
        fn_,
        precision,
        recall,
        f1,
    }
}
