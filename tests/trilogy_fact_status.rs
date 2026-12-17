//! Fact status for auto-ontology-mcp (AOM-225, commit 3db7a228): a corrected value is
//! `superseded`, a withdrawn one `retracted`, and a relation that ended where a newer one
//! of its slot starts is `superseded`.
//!
//! The example is a household's November expenses: rent was first written as 1,000 and
//! then corrected to 1,200, a 50 taxi fare was withdrawn, and 300 of groceries stands.
//! The current facts add up to 1,500; reading every value as current gives 2,550. The
//! model is a mock (no network) that marks the old rent and the taxi fare, and also marks
//! the groceries without any correction in the source, which the engine must not trust.
//!
//! The `auto_ontology_mcp` output (contract 1.5, AOM-231) is loaded into a small stand-in
//! of the store's `add_records` (a record matched to the current row of its key, a
//! superseded or retracted version kept as a row of its own that names its successor),
//! and the sum over rows whose `_status` is not `superseded` or `retracted` must be 1,500.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::pipeline::fact_status::PROMPT_RULE;
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, OutputFormat, SchemaMode};

const EXPENSES: &str = "November expenses for the household.\n\
Rent 1,000 paid on 2026-11-01. Correction: the rent was 1,200, not 1,000.\n\
Taxi fare 50 paid on 2026-11-03. The taxi fare claim was withdrawn because it was a duplicate.\n\
Groceries 300 paid on 2026-11-05.\n\
Rent was paid from Checking until 2026-11-15. From 2026-11-15 rent is paid from Savings.\n";

/// December's rent, first written as 900 and then corrected to 1,000.
const RENT_FIX: &str = "December expenses for the household.\n\
Rent 900 paid on 2026-12-01. Correction: the rent was 1,000, not 900.\n";

/// The same household without any correction or withdrawal.
const PLAIN: &str = "November expenses for the household.\n\
Groceries 300 paid on 2026-11-05.\n";

fn schema() -> OntologySchema {
    serde_json::from_value(json!({
        "entity_types": [
            {"name": "Expense", "description": "Money spent",
             "properties": {
                "name": {"type": "string", "required": true},
                "amount": {"type": "number"},
                "paid_on": {"type": "date"}
             }, "keys": ["name"]},
            {"name": "Account", "description": "A bank account",
             "properties": {"name": {"type": "string", "required": true}},
             "keys": ["name"]}
        ],
        "relation_types": [
            {"name": "PAID_FROM", "source": "Expense", "target": "Account",
             "cardinality": "many_to_one"}
        ]
    }))
    .unwrap()
}

/// What the model answers: every fact it sees, with the statuses it claims.
fn reply(user: &str) -> Value {
    let mut ents = Vec::new();
    let mut rels = Vec::new();
    if user.contains("Rent 1,000") {
        ents.push(json!({"id": "rent_old", "type": "Expense", "name": "Rent",
            "properties": {"amount": 1000, "paid_on": "2026-11-01"},
            "status": "superseded", "evidence": "Rent 1,000 paid on 2026-11-01"}));
        ents.push(json!({"id": "rent", "type": "Expense", "name": "Rent",
            "properties": {"amount": 1200, "paid_on": "2026-11-01"},
            "evidence": "the rent was 1,200"}));
    }
    if user.contains("Rent 900") {
        ents.push(json!({"id": "rent_old", "type": "Expense", "name": "Rent",
            "properties": {"amount": 900, "paid_on": "2026-12-01"},
            "status": "superseded", "evidence": "Rent 900 paid on 2026-12-01"}));
        ents.push(json!({"id": "rent", "type": "Expense", "name": "Rent",
            "properties": {"amount": 1000, "paid_on": "2026-12-01"},
            "evidence": "the rent was 1,000"}));
    }
    if user.contains("Taxi fare 50") {
        ents.push(json!({"id": "taxi", "type": "Expense", "name": "Taxi fare",
            "properties": {"amount": 50, "paid_on": "2026-11-03"},
            "status": "retracted", "retracted_reason": "it was a duplicate",
            "evidence": "Taxi fare 50 paid on 2026-11-03"}));
    }
    if user.contains("Groceries 300") {
        // A claim the source does not back: nothing corrects or withdraws the groceries.
        ents.push(json!({"id": "groc", "type": "Expense", "name": "Groceries",
            "properties": {"amount": 300, "paid_on": "2026-11-05"},
            "status": "superseded", "evidence": "Groceries 300 paid on 2026-11-05"}));
    }
    if user.contains("from Checking") {
        ents.push(
            json!({"id": "chk", "type": "Account", "name": "Checking", "evidence": "Checking"}),
        );
        ents.push(
            json!({"id": "sav", "type": "Account", "name": "Savings", "evidence": "Savings"}),
        );
        rels.push(
            json!({"type": "PAID_FROM", "source_id": "rent", "target_id": "chk",
            "properties": {"valid_until": "2026-11-15"},
            "evidence": "Rent was paid from Checking until 2026-11-15"}),
        );
        rels.push(
            json!({"type": "PAID_FROM", "source_id": "rent", "target_id": "sav",
            "properties": {"valid_from": "2026-11-15"},
            "evidence": "From 2026-11-15 rent is paid from Savings"}),
        );
    }
    json!({"entities": ents, "relations": rels})
}

fn engine() -> (Arc<OntologyEngine>, Arc<Mutex<Vec<String>>>) {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let p = prompts.clone();
    let mock = MockModelProvider::new("expenses").with_handler(move |req, _| {
        if !req.system_prompt.starts_with("SCHEMA_EXTRACTION") {
            return Ok(json!({"entities": [], "relations": []}).to_string());
        }
        p.lock().unwrap().push(req.system_prompt.clone());
        Ok(reply(&req.user_prompt).to_string())
    });
    engine.register_provider(Arc::new(mock), true);
    (engine, prompts)
}

async fn extract(engine: &Arc<OntologyEngine>, text: &str, format: OutputFormat) -> Value {
    engine
        .extract_sync(
            text.as_bytes(),
            "expenses.txt".to_string(),
            Some("text/plain".to_string()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                output_format: format,
                ontology_schema: Some(schema()),
                loss_report: true,
                ..Default::default()
            },
        )
        .await
        .expect("extraction")
}

/// One row of the stand-in store.
#[derive(Debug, Default)]
struct Row {
    values: BTreeMap<String, Value>,
    status: String,
    retracted_reason: Option<String>,
    history: Vec<BTreeMap<String, Value>>,
    /// Index of the row that replaced this one.
    superseded_by: Option<usize>,
}

fn is_current(status: &str) -> bool {
    !matches!(status, "superseded" | "retracted")
}

/// auto-ontology-mcp's `add_records` since AOM-231, as far as this test needs it: a
/// record matches the current row of its key columns (`lower(trim())`) and updates it,
/// moving the old values to the history; a record that states `superseded` or `retracted`
/// lands on a retired row with the same values or becomes a new row, never the current
/// one; `_superseded_by: {"keys": {...}}` is resolved to the current row of those keys
/// once the batch is written. A new row is `unverified` by default.
fn load(out: &Value) -> BTreeMap<String, Vec<Row>> {
    let mut store: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    let keys_of = |entity: &str| -> Vec<String> {
        out["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["name"] == entity)
            .and_then(|d| d["keys"].as_array())
            .map(|k| k.iter().map(|x| x.as_str().unwrap().to_string()).collect())
            .unwrap_or_default()
    };
    let norm = |v: &Value| v.as_str().unwrap().trim().to_lowercase();
    for batch in out["records"].as_array().unwrap() {
        let entity = batch["entity"].as_str().unwrap();
        let keys = keys_of(entity);
        assert!(!keys.is_empty(), "{entity} states its keys");
        let rows = store.entry(entity.to_string()).or_default();
        let mut pending: Vec<(usize, Vec<String>)> = Vec::new();
        for rec in batch["records"].as_array().unwrap() {
            let rec = rec.as_object().unwrap();
            let key: Vec<String> = keys.iter().map(|k| norm(&rec[k])).collect();
            let row_key = |r: &Row| keys.iter().map(|k| norm(&r.values[k])).collect::<Vec<_>>();
            let given = |r: &Row| {
                rec.iter()
                    .filter(|(k, _)| !k.starts_with('_'))
                    .all(|(k, v)| r.values.get(k) == Some(v))
            };
            let retired = rec
                .get("_status")
                .and_then(Value::as_str)
                .is_some_and(|s| !is_current(s));
            let at = rows.iter().position(|r| {
                row_key(r) == key && is_current(&r.status) != retired && (!retired || given(r))
            });
            let i = at.unwrap_or_else(|| {
                rows.push(Row {
                    status: "unverified".into(),
                    ..Default::default()
                });
                rows.len() - 1
            });
            let row = &mut rows[i];
            let mut previous = BTreeMap::new();
            for (k, v) in rec.iter().filter(|(k, _)| !k.starts_with('_')) {
                let old = row.values.insert(k.clone(), v.clone());
                if at.is_some() && old.as_ref() != Some(v) {
                    previous.insert(k.clone(), old.unwrap_or(Value::Null));
                }
            }
            if !previous.is_empty() {
                row.history.push(previous);
            }
            if let Some(s) = rec.get("_status").and_then(Value::as_str) {
                row.status = s.to_string();
            }
            if let Some(r) = rec.get("_retracted_reason").and_then(Value::as_str) {
                row.retracted_reason = Some(r.to_string());
            }
            if let Some(by) = rec.get("_superseded_by") {
                let by = by["keys"].as_object().expect("_superseded_by names keys");
                pending.push((i, keys.iter().map(|k| norm(&by[k])).collect()));
            }
        }
        for (i, key) in pending {
            let target = rows
                .iter()
                .position(|r| {
                    is_current(&r.status)
                        && keys.iter().map(|k| norm(&r.values[k])).collect::<Vec<_>>() == key
                })
                .expect("_superseded_by matches a current row");
            rows[i].superseded_by = Some(target);
        }
    }
    store
}

fn amount(v: &Value) -> f64 {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.replace(',', "").parse().ok()))
        .unwrap_or_else(|| panic!("amount {v} is a number"))
}

#[tokio::test]
async fn current_facts_add_up_to_1500_in_the_store() {
    let (engine, prompts) = engine();
    let out = extract(&engine, EXPENSES, OutputFormat::AutoOntologyMcp).await;
    assert_eq!(out["meta"]["contract_version"], "1.6");
    assert!(
        prompts
            .lock()
            .unwrap()
            .iter()
            .any(|p| p.contains(PROMPT_RULE)),
        "a source that corrects and withdraws facts asks the model for their status"
    );

    let store = load(&out);
    let expenses = &store["Expense"];
    assert!(
        out["meta"]["warnings"]
            .as_array()
            .into_iter()
            .flatten()
            .all(|w| !w.as_str().unwrap_or_default().contains("_note")),
        "no version travels in a note"
    );
    let current: f64 = expenses
        .iter()
        .filter(|r| is_current(&r.status))
        .map(|r| amount(&r.values["amount"]))
        .sum();
    let every_value: f64 = expenses
        .iter()
        .map(|r| {
            amount(&r.values["amount"])
                + r.history
                    .iter()
                    .filter_map(|h| h.get("amount"))
                    .map(amount)
                    .sum::<f64>()
        })
        .sum();
    assert_eq!(current, 1500.0, "rows: {expenses:#?}");
    assert_eq!(
        every_value, 2550.0,
        "the old and withdrawn values stay in the store"
    );

    let row = |name: &str| {
        expenses
            .iter()
            .find(|r| r.values["name"] == name)
            .unwrap_or_else(|| panic!("{name} row in {expenses:#?}"))
    };
    let rents: Vec<(usize, &Row)> = expenses
        .iter()
        .enumerate()
        .filter(|(_, r)| r.values["name"] == "Rent")
        .collect();
    assert_eq!(rents.len(), 2, "{expenses:#?}");
    let (now_at, rent) = rents
        .iter()
        .copied()
        .find(|(_, r)| is_current(&r.status))
        .expect("a current rent");
    assert_eq!(rent.status, "unverified");
    assert_eq!(amount(&rent.values["amount"]), 1200.0);
    assert!(
        rent.history.is_empty(),
        "the old value is not written over the current row"
    );
    let (_, old) = rents
        .iter()
        .copied()
        .find(|(_, r)| r.status == "superseded")
        .expect("the corrected rent keeps a row of its own");
    assert_eq!(amount(&old.values["amount"]), 1000.0);
    assert_eq!(old.superseded_by, Some(now_at));
    let taxi = row("Taxi fare");
    assert_eq!(taxi.status, "retracted");
    assert!(
        taxi.retracted_reason
            .as_deref()
            .is_some_and(|r| r.contains("duplicate")),
        "{taxi:?}"
    );
    assert_eq!(
        row("Groceries").status,
        "unverified",
        "an unbacked claim is dropped"
    );

    // The relation that ended where the next one starts is history.
    let rent_concept = out["concepts"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|c| c["name"] == "Rent")
        .expect("Rent concept");
    let rels = rent_concept["relations"].as_array().unwrap();
    let to = |target: &str| {
        rels.iter()
            .find(|r| r["target"] == target)
            .unwrap_or_else(|| panic!("paid_from {target} in {rels:?}"))
    };
    assert_eq!(to("Checking")["status"], "superseded");
    assert!(to("Savings").get("status").is_none());
}

#[tokio::test]
async fn retired_rows_travel_with_superseded_by() {
    let (engine, _) = engine();
    let out = extract(&engine, RENT_FIX, OutputFormat::AutoOntologyMcp).await;
    let batch = out["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["entity"] == "Expense")
        .expect("Expense batch");
    let rows = batch["records"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "one row per version: {rows:#?}");
    let (current, old) = (&rows[0], &rows[1]);
    assert_eq!(amount(&current["amount"]), 1000.0, "current record first");
    assert!(current.get("_status").is_none() && current.get("_superseded_by").is_none());
    assert_eq!(amount(&old["amount"]), 900.0);
    assert_eq!(old["_status"], "superseded");
    assert_eq!(
        old["_superseded_by"]["keys"],
        json!({"name": current["name"]}),
        "the old version names the current record by its key"
    );
    assert_eq!(current["name"], old["name"], "one key");

    let store = load(&out);
    let rents = &store["Expense"];
    assert_eq!(rents.len(), 2);
    assert_eq!(rents[1].superseded_by, Some(0));
    let current_sum: f64 = rents
        .iter()
        .filter(|r| is_current(&r.status))
        .map(|r| amount(&r.values["amount"]))
        .sum();
    assert_eq!(current_sum, 1000.0);
}

#[tokio::test]
async fn statuses_reach_the_property_graph_and_the_loss_report() {
    let (engine, _) = engine();
    let pg = extract(&engine, EXPENSES, OutputFormat::PropertyGraph).await;
    let ents = pg["entities"].as_array().unwrap();
    let status_of = |name: &str| -> Vec<Option<&str>> {
        ents.iter()
            .filter(|e| e["properties"]["name"] == name)
            .map(|e| e.get("status").and_then(Value::as_str))
            .collect()
    };
    let mut rent = status_of("Rent");
    rent.sort();
    assert_eq!(rent, vec![None, Some("superseded")]);
    assert_eq!(status_of("Taxi fare"), vec![Some("retracted")]);
    assert_eq!(status_of("Groceries"), vec![None]);
    let taxi = ents
        .iter()
        .find(|e| e["properties"]["name"] == "Taxi fare")
        .unwrap();
    assert!(taxi["retracted_reason"]
        .as_str()
        .unwrap()
        .contains("duplicate"));
    let ended: Vec<&Value> = pg["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r.get("status").is_some())
        .collect();
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert_eq!(ended[0]["status"], "superseded");
    assert_eq!(ended[0]["properties"]["valid_until"], "2026-11-15");
    // PAID_FROM is many_to_one: the rent has one current account, the ended edge is
    // marked. Meta Ontology Lean's closed-world check reads every edge whatever its
    // `status`, so the README says to drop retired facts before it.
    let mut current_paid_from: BTreeMap<&str, usize> = BTreeMap::new();
    for r in pg["relations"].as_array().unwrap() {
        if r["type"] == "PAID_FROM" && r.get("status").is_none() {
            *current_paid_from
                .entry(r["source_id"].as_str().unwrap())
                .or_default() += 1;
        }
    }
    assert!(
        !current_paid_from.is_empty() && current_paid_from.values().all(|&n| n == 1),
        "{current_paid_from:?}"
    );
    assert_eq!(
        pg["meta"]["loss_report"]["fact_status"],
        json!({"kept": 3, "total": 3})
    );

    // Turtle and JSON-LD keep the ended PAID_FROM only as an `rdf:Statement`: a plain
    // triple would read as current in RDF whatever the statement says (MOL-122).
    for format in [OutputFormat::Turtle, OutputFormat::JsonLd] {
        let out = extract(&engine, EXPENSES, format).await;
        let report = &out["meta"]["loss_report"];
        assert_eq!(
            report["fact_status"],
            json!({"kept": 3, "total": 3}),
            "{format:?}"
        );
    }
    let ld = extract(&engine, EXPENSES, OutputFormat::JsonLd).await;
    let graph = ld["@graph"].as_array().unwrap();
    let ended = graph
        .iter()
        .find(|n| n["@type"] == "rdf:Statement" && n["fact_status"] == "superseded")
        .expect("the ended PAID_FROM is a statement");
    let (s, o) = (&ended["rdf:subject"]["@id"], &ended["rdf:object"]["@id"]);
    // The old and the corrected rent share one IRI: every node of it counts.
    let accounts: Vec<&Value> = graph
        .iter()
        .filter(|n| &n["@id"] == s && n["@type"] != "rdf:Statement")
        .flat_map(|n| n["paid_from"].as_array().into_iter().flatten())
        .map(|x| &x["@id"])
        .collect();
    assert_eq!(accounts.len(), 1, "{accounts:?}");
    assert_ne!(accounts[0], o, "the ended account is no direct edge");
    let graphml = extract(&engine, EXPENSES, OutputFormat::GraphMl).await;
    let report = &graphml["meta"]["loss_report"];
    assert_eq!(report["fact_status"]["total"], 3);
    assert!(
        report["losses"]
            .as_array()
            .unwrap()
            .iter()
            .any(|l| l["feature"] == "fact_status"),
        "a format without the status reports it lost: {report}"
    );
}

#[tokio::test]
async fn a_source_without_corrections_keeps_the_plain_prompt_and_no_status() {
    let (engine, prompts) = engine();
    let out = extract(&engine, PLAIN, OutputFormat::AutoOntologyMcp).await;
    let prompts = prompts.lock().unwrap();
    assert!(!prompts.is_empty());
    assert!(prompts.iter().all(|p| !p.contains(PROMPT_RULE)));
    let rows: Vec<&Value> = out["records"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|b| b["records"].as_array().unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].get("_status").is_none(), "{rows:?}");
}

/// Loads the output into a real auto-ontology-mcp store and queries the current facts.
/// Needs Python with `auto_ontology_mcp` importable (`AOM_PYTHON`, default `python3`);
/// run with `cargo test --test trilogy_fact_status -- --ignored`.
#[tokio::test]
#[ignore = "needs auto-ontology-mcp installed"]
async fn a_real_store_answers_1500() {
    let (engine, _) = engine();
    let out = extract(&engine, EXPENSES, OutputFormat::AutoOntologyMcp).await;
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("out.json");
    std::fs::write(&payload, out.to_string()).unwrap();
    let table = out["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["name"] == "Expense")
        .and_then(|d| d["table"].as_str())
        .expect("Expense table");
    let script = r#"
import json, sys
from auto_ontology_mcp.config import Settings
from auto_ontology_mcp.knowledge import KNOWLEDGE_DS
from auto_ontology_mcp.service import OntologyService
from auto_ontology_mcp.trilogy import ingest_ontology_anything
svc = OntologyService(Settings.from_env())
payload = json.load(open(sys.argv[1]))
first = ingest_ontology_anything(svc, payload)
second = ingest_ontology_anything(svc, payload)
q = lambda sql: svc.run_sql(sql.format(sys.argv[2]), datasource=KNOWLEDGE_DS)["rows"]
print(json.dumps({
    "sum": q("SELECT SUM(amount) AS s FROM {} WHERE _status NOT IN ('superseded','retracted')"),
    "rows": q("SELECT id, name, amount, _status, _superseded_by, _retracted_reason FROM {} ORDER BY id"),
    "first": first["records"], "second": second["records"],
    "stale": len(first.get("stale_facts", [])) + len(second.get("stale_facts", [])),
}, default=str))
"#;
    let python = std::env::var("AOM_PYTHON").unwrap_or_else(|_| "python3".into());
    let run = std::process::Command::new(python)
        .args(["-c", script, payload.to_str().unwrap(), table])
        .env("AUTO_ONTOLOGY_HOME", dir.path())
        .output()
        .expect("python runs");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let res: Value = serde_json::from_slice(&run.stdout).expect("JSON");
    assert!(res["sum"].to_string().contains("1500"), "{res}");
    assert_eq!(res["stale"], 0, "{res}");
    // The old rent is a row of its own that points at the current one; the withdrawn
    // taxi fare keeps its reason.
    let rows = res["rows"].as_array().unwrap();
    let cell = |r: &Value, i: usize| {
        r.as_array().map(|a| a[i].clone()).unwrap_or_else(|| {
            r[[
                "id",
                "name",
                "amount",
                "_status",
                "_superseded_by",
                "_retracted_reason",
            ][i]]
                .clone()
        })
    };
    let rent_now = rows
        .iter()
        .find(|r| cell(r, 1) == "Rent" && cell(r, 3) != "superseded")
        .expect("current rent");
    let rent_old = rows
        .iter()
        .find(|r| cell(r, 1) == "Rent" && cell(r, 3) == "superseded")
        .expect("old rent row");
    assert_eq!(cell(rent_old, 4), cell(rent_now, 0), "{res}");
    assert!(rows.iter().any(|r| cell(r, 3) == "retracted"), "{res}");
    // Loading the same document again adds no row (rows are read after both loads).
    assert_eq!(res["second"]["Expense"]["inserted"], 0, "{res}");
    assert_eq!(rows.len(), 4, "{res}");
}
