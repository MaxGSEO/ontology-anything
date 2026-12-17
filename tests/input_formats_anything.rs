//! New inputs, each run offline end to end: ZIP archives (with zip-bomb, path traversal,
//! entry-count, total-size and nesting limits), source code in six languages, chat
//! exports (Slack, Discord, KakaoTalk, WhatsApp), iCalendar, vCard, RTF, ODT, Jupyter
//! notebooks, GeoJSON, GPX and Parquet. Every test checks entities, relations and that
//! every fact says where in the input it comes from. Diagram images get the
//! arrows-as-relations instruction; other images do not.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

use serde_json::Value;
use std::path::Path;
use std::sync::{Arc, Mutex};

use oa_convert::archive::ZipLimits;
use ontology_engine::api::OntologyEngine;
use ontology_engine::cli::{content_type_for, walk_inputs};
use ontology_engine::config::{EngineConfig, PreprocessingConfig};
use ontology_engine::preprocess::preprocess_parts;
use ontology_engine::preprocess::structured::preprocess_zip_with;
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, SchemaMode};

fn no_key() {
    std::env::remove_var("OPENROUTER_API_KEY");
}

fn offline() -> Arc<OntologyEngine> {
    no_key();
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

/// Auto mode, no schema: everything the reader found comes back.
async fn run(engine: &Arc<OntologyEngine>, data: &[u8], name: &str) -> Value {
    run_with(engine, data, name, ExtractionOptions::default()).await
}

async fn run_with(
    engine: &Arc<OntologyEngine>,
    data: &[u8],
    name: &str,
    opts: ExtractionOptions,
) -> Value {
    let ct = content_type_for(Path::new(name)).map(str::to_string);
    engine
        .extract_sync(data, name.to_string(), ct, opts)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn arr<'a>(doc: &'a Value, key: &str) -> &'a Vec<Value> {
    doc[key].as_array().unwrap()
}

fn entity<'a>(doc: &'a Value, ty: &str, name: &str) -> &'a Value {
    arr(doc, "entities")
        .iter()
        .find(|e| e["type"] == ty && e["properties"]["name"] == name)
        .unwrap_or_else(|| {
            let got: Vec<String> = arr(doc, "entities")
                .iter()
                .map(|e| format!("{}:{}", e["type"], e["properties"]["name"]))
                .collect();
            panic!("no {ty} {name:?} in {got:?}")
        })
}

fn name_of(doc: &Value, id: &Value) -> String {
    arr(doc, "entities")
        .iter()
        .find(|e| e["id"] == *id)
        .and_then(|e| e["properties"]["name"].as_str())
        .unwrap_or("")
        .to_string()
}

/// The relation `ty` from `src` to `dst` (by entity name).
fn relation<'a>(doc: &'a Value, ty: &str, src: &str, dst: &str) -> &'a Value {
    arr(doc, "relations")
        .iter()
        .find(|r| {
            r["type"] == ty
                && name_of(doc, &r["source_id"]) == src
                && name_of(doc, &r["target_id"]) == dst
        })
        .unwrap_or_else(|| {
            let got: Vec<String> = arr(doc, "relations")
                .iter()
                .map(|r| {
                    format!(
                        "{} {} -> {}",
                        r["type"],
                        name_of(doc, &r["source_id"]),
                        name_of(doc, &r["target_id"])
                    )
                })
                .collect();
            panic!("no {ty} {src} -> {dst} in {got:#?}")
        })
}

const PLACE_KEYS: [&str; 10] = [
    "file",
    "line",
    "cell",
    "timestamp",
    "pointer",
    "paragraph",
    "page",
    "sheet",
    "char_start",
    "chunk_id",
];

/// Every entity and relation has a provenance, each naming a place in the input.
fn assert_located(doc: &Value) {
    let facts = arr(doc, "entities").iter().chain(arr(doc, "relations"));
    let mut n = 0;
    for f in facts {
        let provs = f["provenance"].as_array().unwrap();
        assert!(!provs.is_empty(), "fact without provenance: {f}");
        for p in provs {
            assert!(
                PLACE_KEYS.iter().any(|k| !p[k].is_null()),
                "provenance without a location: {p} in {f}"
            );
        }
        n += 1;
    }
    assert!(n > 0, "no facts at all");
}

fn assert_no_model(doc: &Value) {
    assert_eq!(doc["meta"]["ai_calls"], 0, "{}", doc["meta"]);
    assert_eq!(doc["meta"]["route"], "deterministic", "{}", doc["meta"]);
}

// ---------------------------------------------------------------------------------------
// Source code
// ---------------------------------------------------------------------------------------

const PY: &str = "import os\nfrom billing.tax import rate as tax_rate\n\n\
class Invoice(Base):\n    def total(self):\n        return self.subtotal() * tax_rate()\n\n    def subtotal(self):\n        return os.path.getsize('x')\n\n\
def main():\n    inv = Invoice()\n    print(inv.total())\n";

const JS: &str = "import { send } from './mailer.js';\nconst fs = require('fs');\n\n\
export class Notifier {\n  notify(user) {\n    return send(this.format(user));\n  }\n  format(user) {\n    return fs.readFileSync(user);\n  }\n}\n\n\
export function run() {\n  const n = new Notifier();\n  n.notify('a');\n}\n";

const TS: &str = "import { Client } from \"@acme/sdk\";\n\n\
export class Repo implements Store {\n  constructor(private c: Client) {}\n  async load(id: string): Promise<Item> {\n    return this.decode(await this.c.get(id));\n  }\n  decode(raw: unknown): Item {\n    return parse(raw);\n  }\n}\n\n\
export const parse = (raw: unknown): Item => {\n  return raw as Item;\n};\n";

const RS: &str = "use std::collections::HashMap;\nuse crate::db::connect;\n\n\
pub struct Ledger { rows: HashMap<String, i64> }\n\n\
impl Ledger {\n    pub fn open() -> Self {\n        let _c = connect();\n        Ledger { rows: HashMap::new() }\n    }\n    pub fn post(&mut self, k: &str) { self.check(k); }\n    fn check(&self, k: &str) { println!(\"{k}\"); }\n}\n\n\
fn main() {\n    let mut l = Ledger::open();\n    l.post(\"a\");\n}\n";

const GO: &str = "package ledger\n\nimport (\n\t\"fmt\"\n\t\"strings\"\n)\n\n\
type Ledger struct {\n\trows map[string]int\n}\n\n\
func (l *Ledger) Post(k string) {\n\tl.check(strings.TrimSpace(k))\n}\n\n\
func (l *Ledger) check(k string) {\n\tfmt.Println(k)\n}\n\n\
func New() *Ledger {\n\treturn &Ledger{}\n}\n";

const JAVA: &str = "package com.acme.ledger;\n\nimport java.util.Map;\nimport java.util.HashMap;\n\n\
public class Ledger extends Book implements Auditable {\n  private final Map<String, Integer> rows = new HashMap<>();\n\n  public void post(String k) {\n    check(k);\n    rows.put(k, 1);\n  }\n\n  private void check(String k) {\n    System.out.println(k);\n  }\n}\n";

/// (file, source, a call `caller -> callee`, an import `module -> target`, caller line)
type Case = (&'static str, &'static str, Pair, Pair, u64);
type Pair = (&'static str, &'static str);

#[tokio::test]
async fn source_code_in_six_languages_is_read_without_a_model() {
    let engine = offline();
    let cases: [Case; 6] = [
        (
            "billing/invoice.py",
            PY,
            (
                "billing.invoice.Invoice.total",
                "billing.invoice.Invoice.subtotal",
            ),
            ("billing.invoice", "billing.tax"),
            5,
        ),
        (
            "src/notifier.js",
            JS,
            ("src/notifier.Notifier.notify", "./mailer.js.send"),
            ("src/notifier", "fs"),
            5,
        ),
        (
            "src/repo.ts",
            TS,
            ("src/repo.Repo.decode", "src/repo.parse"),
            ("src/repo", "@acme/sdk"),
            8,
        ),
        (
            "src/ledger.rs",
            RS,
            ("src/ledger::main", "src/ledger::Ledger.open"),
            ("src/ledger", "crate::db"),
            15,
        ),
        (
            "ledger/ledger.go",
            GO,
            ("ledger.Ledger.Post", "ledger.Ledger.check"),
            ("ledger", "strings"),
            12,
        ),
        (
            "Ledger.java",
            JAVA,
            (
                "com.acme.ledger.Ledger.post",
                "com.acme.ledger.Ledger.check",
            ),
            ("com.acme.ledger", "java.util"),
            9,
        ),
    ];
    for (file, src, (caller, callee), (module, import), caller_line) in cases {
        let doc = run(&engine, src.as_bytes(), file).await;
        assert_no_model(&doc);
        assert_located(&doc);
        let f = arr(&doc, "entities")
            .iter()
            .find(|e| e["properties"]["name"] == caller)
            .unwrap_or_else(|| panic!("{file}: no {caller}"));
        assert!(
            matches!(f["type"].as_str(), Some("Function" | "Method")),
            "{file}: {f}"
        );
        let p = &f["provenance"][0];
        assert_eq!(p["file"], file, "{file}");
        assert_eq!(p["line"], caller_line, "{file}: {p}");
        assert!(p["evidence"].as_str().unwrap().len() > 3);
        let call = relation(&doc, "CALLS", caller, callee);
        assert_eq!(call["provenance"][0]["file"], file);
        assert!(call["provenance"][0]["line"].as_u64().unwrap() > caller_line - 1);
        let imp = relation(&doc, "IMPORTS", module, import);
        assert!(
            imp["provenance"][0]["line"].as_u64().unwrap() <= 5,
            "{file}"
        );
        assert!(arr(&doc, "relations")
            .iter()
            .any(|r| r["type"] == "DEFINES"));
    }
    // A class's methods and its parents.
    let doc = run(&engine, JAVA.as_bytes(), "Ledger.java").await;
    relation(
        &doc,
        "HAS_METHOD",
        "com.acme.ledger.Ledger",
        "com.acme.ledger.Ledger.post",
    );
    relation(&doc, "EXTENDS", "com.acme.ledger.Ledger", "Book");
    relation(&doc, "IMPLEMENTS", "com.acme.ledger.Ledger", "Auditable");
}

// ---------------------------------------------------------------------------------------
// Chat exports
// ---------------------------------------------------------------------------------------

const SLACK: &str = r#"[
 {"type":"message","user":"U1","text":"Atlas ships Friday","ts":"1704445200.000100","user_profile":{"real_name":"Alice Park"}},
 {"type":"message","user":"U2","text":"<@U1> great, I will tell the team","ts":"1704445260.000200","thread_ts":"1704445200.000100","user_profile":{"real_name":"Bob Lee"}},
 {"type":"message","subtype":"channel_join","user":"U3","text":"joined","ts":"1704445300.000300"}
]"#;

const DISCORD: &str = r#"{"guild":{"id":"1","name":"Acme"},"channel":{"id":"2","name":"launch","type":"GuildTextChat"},
 "messages":[
  {"id":"10","type":"Default","timestamp":"2024-01-05T09:00:00+00:00","content":"Release at noon","author":{"id":"a","name":"alice","nickname":"Alice Park"},"mentions":[]},
  {"id":"11","type":"Reply","timestamp":"2024-01-05T09:05:00+00:00","content":"Ack","author":{"id":"b","name":"bob","nickname":"Bob Lee"},"reference":{"messageId":"10"},"mentions":[{"id":"a","name":"alice","nickname":"Alice Park"}]}
 ],"messageCount":2}"#;

const KAKAO_KO: &str =
    "프로젝트 아틀라스 님과 카카오톡 대화\n저장한 날짜 : 2024-01-05 18:00:00\n\n\
--------------- 2024년 1월 5일 금요일 ---------------\n\
[솔나루] [오전 9:15] 배포 일정 공유드려요\n\
[박민수] [오후 1:02] 확인했습니다\n두 번째 줄입니다\n";

const KAKAO_EN: &str = "Talk_2024.1.5 18:00-1.txt\nDate Saved : 2024-01-05 18:00:00\n\n\
January 5, 2024 at 9:15 AM, Alice Park : Deploy plan attached\n\
January 5, 2024 at 1:02 PM, Bob Lee : Looks good @Alice Park\n\
January 5, 2024 at 1:03 PM, Alice Park : Thanks\n";

const WA_ANDROID: &str = "31/12/2023, 21:15 - Messages and calls are end-to-end encrypted.\n\
31/12/2023, 21:15 - Alice Park: Happy new year team\n\
31/12/2023, 21:16 - Bob Lee: Same to you\nsee you monday\n\
31/12/2023, 21:17 - Alice Park: 🎉\n";

const WA_IOS: &str = "[1/5/24, 9:15:04 AM] Alice Park: Standup in 5\n\
[1/5/24, 9:15:30 AM] Bob Lee: On my way\n\
[1/5/24, 9:16:02 AM] Alice Park: 👍\n";

#[tokio::test]
async fn chat_exports_name_speakers_messages_and_threads() {
    let engine = offline();
    let cases: [(&str, &str, &str, &str, &str); 6] = [
        (
            "launch/2024-01-05.json",
            SLACK,
            "Alice Park",
            "Bob Lee",
            "2024-01-05T09:00:00Z",
        ),
        (
            "discord.json",
            DISCORD,
            "Alice Park",
            "Bob Lee",
            "2024-01-05T09:00:00+00:00",
        ),
        (
            "kakao.txt",
            KAKAO_KO,
            "솔나루",
            "박민수",
            "2024-01-05T09:15",
        ),
        (
            "kakao_en.txt",
            KAKAO_EN,
            "Alice Park",
            "Bob Lee",
            "2024-01-05T09:15",
        ),
        (
            "WhatsApp Chat with Team.txt",
            WA_ANDROID,
            "Alice Park",
            "Bob Lee",
            "2023-12-31T21:15",
        ),
        (
            "wa_ios.txt",
            WA_IOS,
            "Alice Park",
            "Bob Lee",
            "2024-01-05T09:15:04",
        ),
    ];
    for (file, text, first, second, first_at) in cases {
        let doc = run(&engine, text.as_bytes(), file).await;
        assert_no_model(&doc);
        assert_located(&doc);
        let a = entity(&doc, "Person", first);
        let p = &a["provenance"][0];
        assert_eq!(p["timestamp"], first_at, "{file}: {p}");
        assert_eq!(p["file"], file, "{file}");
        entity(&doc, "Person", second);
        let msg = format!("{first} {first_at}");
        let posted = relation(&doc, "POSTED", first, &msg);
        assert_eq!(posted["provenance"][0]["timestamp"], first_at, "{file}");
        let convs: Vec<&Value> = arr(&doc, "entities")
            .iter()
            .filter(|e| e["type"] == "Conversation")
            .collect();
        assert_eq!(convs.len(), 1, "{file}");
        let conv = convs[0]["properties"]["name"].as_str().unwrap();
        relation(&doc, "POSTED_IN", &msg, conv);
        relation(&doc, "PARTICIPATES_IN", second, conv);
    }

    // Threads: a reply cites the parent's timestamp as its thread.
    let doc = run(&engine, SLACK.as_bytes(), "launch/2024-01-05.json").await;
    let reply = relation(
        &doc,
        "REPLIES_TO",
        "Bob Lee 2024-01-05T09:01:00Z",
        "Alice Park 2024-01-05T09:00:00Z",
    );
    assert_eq!(reply["provenance"][0]["thread"], "2024-01-05T09:00:00Z");
    relation(&doc, "REPLIED_TO", "Bob Lee", "Alice Park");
    relation(
        &doc,
        "MENTIONS",
        "Bob Lee 2024-01-05T09:01:00Z",
        "Alice Park",
    );
    entity(&doc, "Conversation", "#launch");
    assert!(
        !arr(&doc, "entities")
            .iter()
            .any(|e| e["properties"]["name"] == "U3"),
        "join events are not messages"
    );
    let doc = run(&engine, DISCORD.as_bytes(), "discord.json").await;
    let r = relation(
        &doc,
        "REPLIES_TO",
        "Bob Lee 2024-01-05T09:05:00+00:00",
        "Alice Park 2024-01-05T09:00:00+00:00",
    );
    assert_eq!(r["provenance"][0]["pointer"], "/messages/1");
    relation(&doc, "PART_OF", "#launch", "Acme");
    // KakaoTalk: the header names the room, continuation lines join their message, lines
    // are cited.
    let doc = run(&engine, KAKAO_KO.as_bytes(), "kakao.txt").await;
    let m = entity(&doc, "Message", "박민수 2024-01-05T13:02");
    assert_eq!(m["properties"]["text"], "확인했습니다\n두 번째 줄입니다");
    assert_eq!(m["provenance"][0]["line"], 6);
    entity(&doc, "Conversation", "프로젝트 아틀라스");
    let doc = run(&engine, KAKAO_EN.as_bytes(), "kakao_en.txt").await;
    relation(&doc, "MENTIONS", "Bob Lee 2024-01-05T13:02", "Alice Park");
    // WhatsApp: the system notice is not a message; the chat is named after the file.
    let doc = run(
        &engine,
        WA_ANDROID.as_bytes(),
        "WhatsApp Chat with Team.txt",
    )
    .await;
    entity(&doc, "Conversation", "Team");
    let msgs = arr(&doc, "entities")
        .iter()
        .filter(|e| e["type"] == "Message")
        .count();
    assert_eq!(msgs, 3);
}

// ---------------------------------------------------------------------------------------
// Calendar and contacts
// ---------------------------------------------------------------------------------------

const ICS: &str = "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:Team\r\nBEGIN:VEVENT\r\nUID:launch-1@acme\r\n\
DTSTART:20240105T090000Z\r\nDTEND:20240105T100000Z\r\nSUMMARY:Atlas launch review\r\nLOCATION:Room 4B\r\n\
ORGANIZER;CN=Alice Park:mailto:alice@acme.io\r\nATTENDEE;CN=Bob Lee;ROLE=REQ-PARTICIPANT;PARTSTAT=ACCEPTED:mailto:bob@acme.io\r\n\
ATTENDEE;CN=\"Sol, Naru\";ROLE=OPT-PARTICIPANT:mailto:naru@acme.io\r\nDESCRIPTION:Go/no-go for\\n the launch\r\n\
BEGIN:VALARM\r\nACTION:DISPLAY\r\nDESCRIPTION:Reminder\r\nEND:VALARM\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";

const VCF: &str =
    "BEGIN:VCARD\nVERSION:3.0\nFN:Alice Park\nN:Park;Alice;;;\nORG:Acme Corp;Platform\nTITLE:CTO\n\
EMAIL;TYPE=work:alice@acme.io\nTEL;TYPE=cell:+1 555 0100\nEND:VCARD\n\
BEGIN:VCARD\nVERSION:2.1\nN:Lee;Bob\nORG:Acme Corp\nitem1.EMAIL:bob@acme.io\nEND:VCARD\n";

#[tokio::test]
async fn calendars_and_contacts_become_people_events_and_organizations() {
    let engine = offline();
    let doc = run(&engine, ICS.as_bytes(), "team.ics").await;
    assert_no_model(&doc);
    assert_located(&doc);
    let ev = entity(&doc, "Event", "Atlas launch review");
    assert_eq!(ev["properties"]["start"], "2024-01-05T09:00:00Z");
    assert_eq!(ev["properties"]["description"], "Go/no-go for\n the launch");
    assert_eq!(ev["provenance"][0]["line"], 8);
    assert_eq!(ev["provenance"][0]["file"], "team.ics");
    let org = relation(&doc, "ORGANIZES", "Alice Park", "Atlas launch review");
    assert_eq!(org["provenance"][0]["line"], 10);
    let att = relation(&doc, "ATTENDS", "Bob Lee", "Atlas launch review");
    assert_eq!(att["properties"]["status"], "accepted");
    relation(&doc, "ATTENDS", "Sol, Naru", "Atlas launch review");
    relation(&doc, "HELD_AT", "Atlas launch review", "Room 4B");
    relation(&doc, "PART_OF", "Atlas launch review", "Team");
    assert_eq!(
        entity(&doc, "Person", "Bob Lee")["properties"]["email"],
        "bob@acme.io"
    );

    let doc = run(&engine, VCF.as_bytes(), "contacts.vcf").await;
    assert_no_model(&doc);
    assert_located(&doc);
    let alice = entity(&doc, "Person", "Alice Park");
    assert_eq!(alice["properties"]["title"], "CTO");
    assert_eq!(alice["properties"]["email"], "alice@acme.io");
    assert_eq!(alice["properties"]["phone"], "+1 555 0100");
    assert_eq!(alice["properties"]["department"], "Platform");
    assert_eq!(alice["provenance"][0]["line"], 3);
    let w = relation(&doc, "WORKS_AT", "Alice Park", "Acme Corp");
    assert_eq!(w["properties"]["title"], "CTO");
    assert_eq!(w["provenance"][0]["line"], 5);
    relation(&doc, "WORKS_AT", "Bob Lee", "Acme Corp");
    assert_eq!(
        entity(&doc, "Person", "Bob Lee")["properties"]["email"],
        "bob@acme.io"
    );

    // A strict schema keeps only its own types.
    let schema: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Person\n  - name: Organization\nrelation_types:\n  - { name: WORKS_AT, source: Person, target: Organization }\n",
    )
    .unwrap();
    let doc = run_with(
        &engine,
        ICS.as_bytes(),
        "team.ics",
        ExtractionOptions {
            schema_mode: SchemaMode::Strict,
            ontology_schema: Some(schema.clone()),
            ..Default::default()
        },
    )
    .await;
    assert!(arr(&doc, "entities").iter().all(|e| e["type"] == "Person"));
    assert!(arr(&doc, "relations").is_empty());
    let doc = run_with(
        &engine,
        VCF.as_bytes(),
        "contacts.vcf",
        ExtractionOptions {
            schema_mode: SchemaMode::Strict,
            ontology_schema: Some(schema),
            ..Default::default()
        },
    )
    .await;
    relation(&doc, "WORKS_AT", "Alice Park", "Acme Corp");
}

// ---------------------------------------------------------------------------------------
// Maps
// ---------------------------------------------------------------------------------------

const GEOJSON: &str = r#"{"type":"FeatureCollection","name":"Campus","features":[
 {"type":"Feature","properties":{"name":"North Campus","zone":"A"},"geometry":{"type":"Polygon","coordinates":[[[126.0,37.0],[127.0,37.0],[127.0,38.0],[126.0,38.0],[126.0,37.0]]]}},
 {"type":"Feature","id":7,"properties":{"name":"Library","floors":4},"geometry":{"type":"Point","coordinates":[126.5,37.5]}},
 {"type":"Feature","properties":{"name":"Harbor"},"geometry":{"type":"Point","coordinates":[129.0,35.1]}},
 {"type":"Feature","properties":{"name":"Shuttle"},"geometry":{"type":"LineString","coordinates":[[126.1,37.1],[126.9,37.9]]}}
]}"#;

const GPX: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
  <metadata><name>Morning ride</name><author><name>Alice Park</name></author></metadata>
  <wpt lat="37.5665" lon="126.9780"><name>City Hall</name><ele>38</ele></wpt>
  <wpt lat="37.5796" lon="126.9770"><name>Palace</name></wpt>
  <rte><name>Tour</name>
    <rtept lat="37.5665" lon="126.9780"><name>City Hall</name></rtept>
    <rtept lat="37.5796" lon="126.9770"><name>Palace</name></rtept>
  </rte>
  <trk><name>Ride</name><type>cycling</type><trkseg>
    <trkpt lat="37.5666" lon="126.9781"><ele>40</ele><time>2024-01-05T07:00:00Z</time></trkpt>
    <trkpt lat="37.5700" lon="126.9779"><ele>45</ele><time>2024-01-05T07:05:00Z</time></trkpt>
    <trkpt lat="37.5795" lon="126.9771"><ele>52</ele><time>2024-01-05T07:12:00Z</time></trkpt>
  </trkseg></trk>
</gpx>
"#;

#[tokio::test]
async fn geojson_and_gpx_become_places_routes_and_tracks() {
    let engine = offline();
    let doc = run(&engine, GEOJSON.as_bytes(), "campus.geojson").await;
    assert_no_model(&doc);
    assert_located(&doc);
    let lib = entity(&doc, "Place", "Library");
    assert_eq!(lib["properties"]["floors"], 4);
    assert_eq!(lib["properties"]["latitude"], 37.5);
    assert_eq!(lib["properties"]["geometry_type"], "Point");
    assert_eq!(lib["provenance"][0]["pointer"], "/features/1");
    assert_eq!(lib["provenance"][0]["file"], "campus.geojson");
    let north = entity(&doc, "Place", "North Campus");
    assert_eq!(
        north["properties"]["bbox"],
        serde_json::json!([126.0, 37.0, 127.0, 38.0])
    );
    assert!(
        entity(&doc, "Place", "Shuttle")["properties"]["length_km"]
            .as_f64()
            .unwrap()
            > 100.0
    );
    let inside = relation(&doc, "LOCATED_IN", "Library", "North Campus");
    assert_eq!(inside["provenance"][0]["pointer"], "/features/1");
    relation(&doc, "CONTAINS", "Campus", "Harbor");
    assert!(!arr(&doc, "relations")
        .iter()
        .any(|r| r["type"] == "LOCATED_IN" && name_of(&doc, &r["source_id"]) == "Harbor"));

    let doc = run(&engine, GPX.as_bytes(), "ride.gpx").await;
    assert_no_model(&doc);
    assert_located(&doc);
    let hall = entity(&doc, "Place", "City Hall");
    assert_eq!(hall["properties"]["elevation_m"], 38.0);
    assert_eq!(hall["provenance"][0]["line"], 4);
    let ride = entity(&doc, "Track", "Ride");
    assert_eq!(ride["properties"]["points"], 3);
    assert_eq!(ride["properties"]["start_time"], "2024-01-05T07:00:00Z");
    assert_eq!(ride["properties"]["kind"], "cycling");
    assert!(ride["properties"]["distance_km"].as_f64().unwrap() > 1.0);
    let pt = relation(&doc, "PASSES_THROUGH", "Tour", "Palace");
    assert_eq!(pt["properties"]["order"], 2);
    assert_eq!(pt["provenance"][0]["line"], 8);
    relation(&doc, "STARTS_AT", "Ride", "City Hall");
    relation(&doc, "ENDS_AT", "Ride", "Palace");
    relation(&doc, "AUTHORED", "Alice Park", "Morning ride");
    relation(&doc, "CONTAINS", "Morning ride", "Ride");
}

// ---------------------------------------------------------------------------------------
// Notebooks
// ---------------------------------------------------------------------------------------

fn notebook() -> String {
    serde_json::json!({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"language": "python", "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "source": ["# Churn study\n", "Alice Park owns this analysis."]},
            {"cell_type": "code", "source": ["import pandas as pd\n", "%matplotlib inline\n", "def load(path):\n", "    return pd.read_csv(path)\n"]},
            {"cell_type": "code", "source": "df = load('churn.csv')\nreport(df)\n"},
            {"cell_type": "code", "source": ["def report(df):\n", "    print(df.describe())\n"]}
        ]
    })
    .to_string()
}

#[tokio::test]
async fn notebooks_read_code_cells_and_keep_markdown_as_prose() {
    let cfg = PreprocessingConfig::default();
    let nb = notebook();
    let parts = preprocess_parts(
        nb.as_bytes(),
        content_type_for(Path::new("churn.ipynb")),
        &cfg,
    )
    .unwrap();
    assert_eq!(parts.len(), 2, "facts part and Markdown part");
    let prose = parts[1].input.chunks[0].text.as_deref().unwrap();
    assert!(prose.contains("Alice Park owns this analysis."), "{prose}");
    assert_eq!(parts[1].input.chunks[0].provenance.doc.cell, Some(1));

    // Offline, the Markdown cell cannot be read; the code facts still come back.
    let engine = offline();
    let doc = run(&engine, nb.as_bytes(), "churn.ipynb").await;
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_eq!(doc["meta"]["partial"], true);
    assert_located(&doc);
    let load = entity(&doc, "Function", "churn.load");
    assert_eq!(load["provenance"][0]["cell"], 2);
    assert_eq!(load["provenance"][0]["line"], 3);
    assert_eq!(load["provenance"][0]["file"], "churn.ipynb");
    let call = relation(&doc, "CALLS", "churn", "churn.report");
    assert_eq!(call["provenance"][0]["cell"], 3);
    assert_eq!(call["provenance"][0]["line"], 2);
    relation(&doc, "CALLS", "churn.load", "pandas.read_csv");
    relation(&doc, "IMPORTS", "churn", "pandas");
}

// ---------------------------------------------------------------------------------------
// RTF, ODT and Parquet: prose to text, tables to the table reader
// ---------------------------------------------------------------------------------------

fn team_schema() -> OntologySchema {
    ontology_engine::cli::load_schema(Path::new("examples/team.schema.yaml")).unwrap()
}

fn team_rows() -> Vec<Vec<String>> {
    std::fs::read_to_string("examples/team.csv")
        .unwrap()
        .lines()
        .map(|l| l.split(',').map(str::to_string).collect())
        .collect()
}

fn strict_team() -> ExtractionOptions {
    ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        ontology_schema: Some(team_schema()),
        ..Default::default()
    }
}

fn rtf_doc() -> Vec<u8> {
    let mut s = String::from(
        "{\\rtf1\\ansi\\ansicpg1252{\\fonttbl{\\f0 Arial;}}{\\info{\\title Team}}\n\\pard Alice Park leads the Atlas caf\\'e9 project.\\par\n",
    );
    for row in team_rows() {
        s.push_str("\\trowd\\pard\\intbl ");
        for c in row {
            s.push_str(&c);
            s.push_str("\\cell ");
        }
        s.push_str("\\row\n");
    }
    s.push_str("\\pard Thanks.\\par}");
    s.into_bytes()
}

fn odt_doc() -> Vec<u8> {
    let rows = team_rows();
    let rows: Vec<Vec<&str>> = rows
        .iter()
        .map(|r| r.iter().map(String::as_str).collect())
        .collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    fixtures::odt(
        "Team",
        &[
            (true, "Team"),
            (false, "Alice Park leads the Atlas project."),
        ],
        &rows,
    )
}

#[tokio::test]
async fn rtf_and_odt_prose_is_text_and_their_tables_are_read_offline() {
    let cfg = PreprocessingConfig::default();
    for (file, data) in [("team.rtf", rtf_doc()), ("team.odt", odt_doc())] {
        let parts = preprocess_parts(&data, content_type_for(Path::new(file)), &cfg).unwrap();
        let text = parts[0].input.chunks[0]
            .text
            .as_deref()
            .unwrap()
            .to_string();
        assert!(
            text.contains("Alice Park leads the Atlas"),
            "{file}: {text}"
        );
        assert!(
            text.contains("| Naru Sol | Product Designer |"),
            "{file}: {text}"
        );
        assert_eq!(parts[0].title.as_deref(), Some("Team"), "{file}");

        let doc = run_with(&offline(), &data, file, strict_team()).await;
        assert_eq!(doc["meta"]["ai_calls"], 0, "{file}");
        assert_located(&doc);
        let naru = entity(&doc, "Person", "Naru Sol");
        assert!(
            naru["provenance"][0]["paragraph"].as_u64().is_some(),
            "{file}: {naru}"
        );
        relation(&doc, "WORKS_AT", "Naru Sol", "Developer Experience");
        relation(&doc, "LEADS", "Alex Chen", "Ontology Engine");
    }
}

fn parquet_team() -> Vec<u8> {
    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    let rows = team_rows();
    let head = &rows[0];
    let msg = format!(
        "message team {{ {} }}",
        head.iter()
            .map(|h| format!("required binary {h} (UTF8);"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let schema = Arc::new(parse_message_type(&msg).unwrap());
    let mut out = Vec::new();
    let mut w = SerializedFileWriter::new(
        &mut out,
        schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    let mut rg = w.next_row_group().unwrap();
    for col in 0..head.len() {
        let mut c = rg.next_column().unwrap().unwrap();
        let vals: Vec<ByteArray> = rows[1..]
            .iter()
            .map(|r| ByteArray::from(r[col].as_str()))
            .collect();
        c.typed::<ByteArrayType>()
            .write_batch(&vals, None, None)
            .unwrap();
        c.close().unwrap();
    }
    rg.close().unwrap();
    w.close().unwrap();
    out
}

#[tokio::test]
async fn parquet_is_read_like_a_csv_file() {
    let data = parquet_team();
    let cfg = PreprocessingConfig::default();
    let parts = preprocess_parts(&data, content_type_for(Path::new("team.parquet")), &cfg).unwrap();
    assert_eq!(parts[0].input.detected_mime, "text/csv");
    let csv = parts[0].input.chunks[0].text.as_deref().unwrap();
    assert!(
        csv.starts_with("person,role,project,language,organization\nAlex Chen,CTO,"),
        "{csv}"
    );
    // No extension, no type: the magic bytes say Parquet.
    assert_eq!(
        preprocess_parts(&data, None, &cfg).unwrap()[0]
            .input
            .detected_mime,
        "text/csv"
    );

    let doc = run_with(&offline(), &data, "team.parquet", strict_team()).await;
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_located(&doc);
    let naru = entity(&doc, "Person", "Naru Sol");
    assert_eq!(naru["properties"]["role"], "Product Designer");
    assert!(naru["provenance"][0]["line"].as_u64().is_some(), "{naru}");
    relation(&doc, "WORKS_AT", "Naru Sol", "Developer Experience");
    relation(&doc, "LEADS", "Mateo Alvarez", "OpenRouter Adapter");
}

// ---------------------------------------------------------------------------------------
// ZIP archives
// ---------------------------------------------------------------------------------------

fn zip_schema() -> OntologySchema {
    let mut s = team_schema();
    let extra: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Module\n  - name: Function\n  - name: Method\n  - name: Event\n\
         relation_types:\n  - { name: DEFINES, source: Module, target: Function }\n  - { name: CALLS, source: Method, target: Method }\n\
         \x20 - { name: ATTENDS, source: Person, target: Event }\n",
    )
    .unwrap();
    s.entity_types.extend(extra.entity_types);
    s.relation_types.extend(extra.relation_types);
    s
}

fn team_csv() -> String {
    std::fs::read_to_string("examples/team.csv").unwrap()
}

#[tokio::test]
async fn zip_reads_every_file_and_names_it_in_each_fact() {
    let inner = fixtures::zip_bytes(&[("cal/standup.ics", ICS.as_bytes())]);
    let csv = team_csv();
    let zip = fixtures::zip_bytes(&[
        ("src/billing/invoice.py", PY.as_bytes()),
        ("data/team.csv", csv.as_bytes()),
        ("chats/WhatsApp Chat with Team.txt", WA_ANDROID.as_bytes()),
        ("archive/old.zip", &inner),
        ("notes/readme.txt", b"Alice Park leads Project Atlas."),
        ("img/scan.png", &png()),
        ("bin/blob.dat", &[0u8, 159, 146, 150, 0, 1, 2, 3]),
        ("__MACOSX/._junk", b"\0\0"),
    ]);
    let engine = offline();
    let doc = run_with(
        &engine,
        &zip,
        "bundle.zip",
        ExtractionOptions {
            schema_mode: SchemaMode::Strict,
            ontology_schema: Some(zip_schema()),
            ..Default::default()
        },
    )
    .await;
    assert_eq!(doc["meta"]["ai_calls"], 0, "{}", doc["meta"]);
    assert_located(&doc);
    // Every fact names the file it came from.
    for f in arr(&doc, "entities").iter().chain(arr(&doc, "relations")) {
        for p in f["provenance"].as_array().unwrap() {
            assert!(p["file"].is_string(), "no file in {p} of {f}");
        }
    }
    // Code: module path from the archive path, line of the definition.
    let total = entity(&doc, "Method", "src.billing.invoice.Invoice.total");
    assert_eq!(total["provenance"][0]["file"], "src/billing/invoice.py");
    assert_eq!(total["provenance"][0]["line"], 5);
    relation(
        &doc,
        "CALLS",
        "src.billing.invoice.Invoice.total",
        "src.billing.invoice.Invoice.subtotal",
    );
    // A table file.
    let naru = entity(&doc, "Person", "Naru Sol");
    assert_eq!(naru["provenance"][0]["file"], "data/team.csv");
    relation(&doc, "WORKS_AT", "Priya Natarajan", "Core Platform Team");
    // A chat file: the same person as in other files is one entity with both sources.
    let bob = entity(&doc, "Person", "Bob Lee");
    let files: Vec<&str> = bob["provenance"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["file"].as_str())
        .collect();
    assert!(
        files.contains(&"chats/WhatsApp Chat with Team.txt"),
        "{files:?}"
    );
    assert!(
        files.contains(&"archive/old.zip/cal/standup.ics"),
        "{files:?}"
    );
    // A nested archive: its path is part of the file name.
    let att = relation(&doc, "ATTENDS", "Bob Lee", "Atlas launch review");
    assert_eq!(
        att["provenance"][0]["file"],
        "archive/old.zip/cal/standup.ics"
    );
    assert_eq!(att["provenance"][0]["line"], 11);
    // Prose goes through the strategy as usual.
    let alice = entity(&doc, "Person", "Alice Park");
    let files: Vec<&str> = alice["provenance"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["file"].as_str())
        .collect();
    assert!(files.contains(&"notes/readme.txt"), "{files:?}");
    // A file that cannot be read (unknown binary) or extracted (an image needs a model
    // offline) is skipped; the rest is kept, and the result says so.
    assert_eq!(doc["meta"]["partial"], true, "{}", doc["meta"]);
    let warnings = doc["meta"]["warnings"].to_string();
    assert!(warnings.contains("bin/blob.dat"), "{warnings}");
    assert!(warnings.contains("img/scan.png"), "{warnings}");
    assert!(!warnings.contains("__MACOSX"), "{warnings}");
}

#[test]
fn zip_limits_stop_bombs_traversal_and_floods() {
    let cfg = PreprocessingConfig::default();
    let ok = ("ok/app.py", PY.as_bytes());

    // A zip bomb: 16 MiB of zeros deflates ~1000:1.
    let zeros = vec![0u8; 16 << 20];
    let bomb = fixtures::zip_bytes(&[("bomb.txt", &zeros), ok]);
    assert!(bomb.len() < 1 << 20);
    let parts = preprocess_parts(&bomb, Some("application/zip"), &cfg).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].file.as_deref(), Some("ok/app.py"));
    let w = parts[0].warnings.join("\n");
    assert!(w.contains("bomb.txt") && w.contains("zip bomb"), "{w}");

    // Path traversal: `..`, absolute paths and drive letters are never read.
    let evil = fixtures::zip_bytes(&[
        ("../../etc/evil.py", PY.as_bytes()),
        ("/abs/evil.py", PY.as_bytes()),
        ("C:/win/evil.py", PY.as_bytes()),
        ok,
    ]);
    let parts = preprocess_parts(&evil, None, &cfg).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].file.as_deref(), Some("ok/app.py"));
    let w = parts[0].warnings.join("\n");
    assert_eq!(w.matches("unsafe path").count(), 3, "{w}");

    // Too many entries: the archive is refused before anything is read.
    let many: Vec<(String, Vec<u8>)> = (0..6)
        .map(|i| (format!("f{i}.py"), PY.as_bytes().to_vec()))
        .collect();
    let many_ref: Vec<(&str, &[u8])> = many
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let flood = fixtures::zip_bytes(&many_ref);
    let limits = ZipLimits {
        max_entries: 5,
        ..ZipLimits::default()
    };
    let err = preprocess_zip_with(&flood, limits, &cfg)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("6 entries") && err.contains("limit is 5"),
        "{err}"
    );
    assert_eq!(
        preprocess_zip_with(&flood, ZipLimits::default(), &cfg)
            .unwrap()
            .len(),
        6
    );

    // Total size: files past the budget are skipped.
    let limits = ZipLimits {
        max_total_bytes: (PY.len() * 2) as u64,
        ..ZipLimits::default()
    };
    let parts = preprocess_zip_with(&flood, limits, &cfg).unwrap();
    assert_eq!(parts.len(), 2);
    assert!(
        parts[0]
            .warnings
            .iter()
            .any(|w| w.contains("total size limit")),
        "{:?}",
        parts[0].warnings
    );

    // Nesting depth: an archive inside an archive inside an archive is not opened.
    let l3 = fixtures::zip_bytes(&[ok]);
    let l2 = fixtures::zip_bytes(&[("l3.zip", &l3)]);
    let l1 = fixtures::zip_bytes(&[("l2.zip", &l2), ok]);
    let limits = ZipLimits {
        max_depth: 2,
        ..ZipLimits::default()
    };
    let parts = preprocess_zip_with(&l1, limits, &cfg).unwrap();
    assert_eq!(parts.len(), 1);
    let w = parts[0].warnings.join("\n");
    assert!(
        w.contains("l2.zip/l3.zip") && w.contains("nested deeper"),
        "{w}"
    );
    let parts = preprocess_zip_with(&l1, ZipLimits::default(), &cfg).unwrap();
    let files: Vec<&str> = parts.iter().filter_map(|p| p.file.as_deref()).collect();
    assert_eq!(files, ["l2.zip/l3.zip/ok/app.py", "ok/app.py"]);

    // An archive whose every file is unreadable is an error that says why.
    let only_bad = fixtures::zip_bytes(&[("../x.py", PY.as_bytes())]);
    let err = preprocess_parts(&only_bad, None, &cfg)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no readable files") && err.contains("unsafe path"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------------------
// Diagrams
// ---------------------------------------------------------------------------------------

fn png() -> Vec<u8> {
    let img = image::RgbImage::from_fn(64, 48, |x, y| {
        if (10..54).contains(&x) && (10..20).contains(&y) || x == 32 {
            image::Rgb([0, 0, 0])
        } else {
            image::Rgb([255, 255, 255])
        }
    });
    let mut out = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

#[tokio::test]
async fn diagram_images_ask_for_arrows_as_relations_and_photos_do_not() {
    no_key();
    let seen: Arc<Mutex<Vec<(String, bool)>>> = Arc::default();
    let log = seen.clone();
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let mock = MockModelProvider::new("vlm").with_handler(move |req, _| {
        log.lock().unwrap().push((
            req.system_prompt.clone(),
            req.modality == ontology_engine::ir::Modality::Image,
        ));
        Ok(if req.system_prompt.starts_with("GROUNDED") {
            "O|o1|1,1,40,10|CEO Alice Park\nO|o2|1,30,40,10|CTO Bob Lee\nE|e1|Person|Alice Park|o1\nE|e2|Person|Bob Lee|o2\nR|MANAGES|e1|e2|v\n".to_string()
        } else {
            r#"{"entities":[{"id":"e1","type":"Person","name":"Alice Park","evidence":"CEO Alice Park"},{"id":"e2","type":"Person","name":"Bob Lee","evidence":"CTO Bob Lee"}],"relations":[{"type":"MANAGES","source_id":"e1","target_id":"e2","evidence":"CEO Alice Park"}]}"#.to_string()
        })
    });
    engine.register_provider(Arc::new(mock), true);
    let opts = || {
        ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        ontology_schema: Some(
            serde_yaml::from_str(
                "entity_types:\n  - name: Person\nrelation_types:\n  - { name: MANAGES, source: Person, target: Person }\n",
            )
            .unwrap(),
        ),
        ..Default::default()
    }
    };
    let instruction = ontology_engine::pipeline::diagram::DIAGRAM_INSTRUCTION;
    let r = engine
        .extract_sync(&png(), "org_chart.png".into(), None, opts())
        .await;
    assert!(r.is_ok(), "{r:?}");
    {
        let calls = seen.lock().unwrap();
        let images: Vec<&String> = calls
            .iter()
            .filter(|(_, img)| *img)
            .map(|(s, _)| s)
            .collect();
        assert!(!images.is_empty(), "no image request was sent");
        assert!(
            images.iter().all(|s| s.ends_with(instruction)),
            "diagram instruction missing"
        );
        assert!(
            calls
                .iter()
                .filter(|(_, img)| !*img)
                .all(|(s, _)| !s.contains(instruction)),
            "text requests must stay unchanged"
        );
    }
    seen.lock().unwrap().clear();
    // Different bytes, so the result cache does not answer.
    let mut photo = png();
    photo.extend_from_slice(&[0; 4]);
    let r = engine
        .extract_sync(&photo, "IMG_0001.png".into(), None, opts())
        .await;
    assert!(r.is_ok(), "{r:?}");
    let calls = seen.lock().unwrap();
    assert!(calls.iter().any(|(_, img)| *img));
    assert!(
        calls.iter().all(|(s, _)| !s.contains(instruction)),
        "photos get no diagram instruction"
    );
}

// ---------------------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------------------

#[test]
fn new_extensions_are_registered_and_folders_pick_them_up() {
    let want = [
        ("a.zip", "application/zip"),
        ("a.py", "text/x-python"),
        ("a.ts", "text/x-typescript"),
        ("a.rs", "text/x-rust"),
        ("a.go", "text/x-go"),
        ("a.java", "text/x-java"),
        ("a.js", "text/javascript"),
        ("a.ipynb", "application/x-ipynb+json"),
        ("a.ics", "text/calendar"),
        ("a.vcf", "text/vcard"),
        ("a.rtf", "application/rtf"),
        ("a.odt", "application/vnd.oasis.opendocument.text"),
        ("a.geojson", "application/geo+json"),
        ("a.gpx", "application/gpx+xml"),
        ("a.parquet", "application/vnd.apache.parquet"),
    ];
    let dir = tempfile::tempdir().unwrap();
    for (name, mime) in want {
        assert_eq!(content_type_for(Path::new(name)), Some(mime), "{name}");
        std::fs::write(dir.path().join(name), b"x").unwrap();
    }
    let found = walk_inputs(dir.path()).unwrap();
    assert_eq!(found.len(), want.len());
    assert!(found.iter().all(|(_, ct)| ct.is_some()), "{found:?}");

    // Chat exports have no extension of their own: their content says what they are.
    let cfg = PreprocessingConfig::default();
    for (text, ct, mime) in [
        (
            SLACK,
            Some("application/json"),
            "application/x-slack-export+json",
        ),
        (DISCORD, None, "application/x-discord-export+json"),
        (KAKAO_KO, Some("text/plain"), "text/x-kakaotalk"),
        (WA_IOS, None, "text/x-whatsapp"),
        (ICS, Some("text/plain"), "text/calendar"),
        (GEOJSON, Some("application/json"), "application/geo+json"),
    ] {
        let (_, got) = ontology_engine::preprocess::detect_modality(text.as_bytes(), ct).unwrap();
        assert_eq!(got, mime);
        assert!(preprocess_parts(text.as_bytes(), ct, &cfg).unwrap()[0]
            .prebuilt
            .is_some());
    }
    // Ordinary text and tables stay on the normal path.
    for (text, ct) in [
        (
            "Alice met Bob on 12/31/23. They talked about Atlas.",
            Some("text/plain"),
        ),
        ("name,role\nAlice,CTO\n", Some("text/csv")),
        (r#"[{"name":"Alice","ts":"x"}]"#, Some("application/json")),
    ] {
        let (_, got) = ontology_engine::preprocess::detect_modality(text.as_bytes(), ct).unwrap();
        assert_eq!(Some(got.as_str()), ct);
    }
}

/// The README's first example: one folder of mixed formats (calendar, chat export,
/// contacts, code), read offline with no schema and no model call.
#[test]
fn readme_mixed_folder_example_runs_offline() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG")
        .args(["extract", "examples/mixed/", "--offline"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<serde_json::Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let files: Vec<&str> = lines.iter().filter_map(|l| l["file"].as_str()).collect();
    assert_eq!(
        files,
        ["launch.ics", "standup.txt", "team.vcf", "verifier.py"]
    );
    for l in &lines {
        let o = &l["ontology"];
        assert_eq!(o["meta"]["ai_calls"], 0, "{l}");
        let rels = o["relations"].as_array().unwrap();
        assert!(!rels.is_empty(), "{l}");
        for r in rels {
            assert_eq!(r["provenance"][0]["file"], l["file"], "{r}");
            assert!(r["provenance"][0]["line"].as_u64().is_some(), "{r}");
        }
    }
}
