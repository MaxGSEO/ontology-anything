//! Junction tables: a table whose rows are relations (`student_id, course_id, grade`), and
//! columns that hold another type's key (`sku` beside `line_id`). Under the user's schema
//! each row becomes one relation with its properties between the two entities it names,
//! whatever the file: CSV, JSON, Markdown, a folder, a ZIP, SQLite, a SQL dump or an
//! upload to the server. What cannot be decided is named in `meta.warnings` and never
//! guessed. Offline: no API key, no network. Every expected value below is written by hand
//! from the literal tables in `tests/fixtures/junction/`.
#![cfg(feature = "documents")]

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/junction");

fn fixture(name: &str) -> String {
    std::fs::read_to_string(Path::new(DIR).join(name)).unwrap()
}

/// `extract <args> --offline` in `dir`; a partial result (exit 3) is a run that did not fail.
fn run_in(dir: &Path, args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .arg("extract")
        .args(args)
        .arg("--offline")
        .output()
        .expect("binary runs");
    assert!(
        matches!(out.status.code(), Some(0 | 3)),
        "{args:?} failed ({:?}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("JSON output")
}

/// Reads a fixture under a fixture schema.
fn read(file: &str, schema: &str, mode: &str) -> Value {
    run_in(Path::new(DIR), &[file, "--schema", schema, "-m", mode])
}

/// Reads literal text under a literal schema, as the file `name`.
fn read_text(name: &str, text: &str, schema: &str, mode: &str) -> Value {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join(name), text).unwrap();
    std::fs::write(tmp.path().join("s.schema.yaml"), schema).unwrap();
    run_in(tmp.path(), &[name, "--schema", "s.schema.yaml", "-m", mode])
}

fn list<'a>(doc: &'a Value, key: &str) -> &'a [Value] {
    doc[key].as_array().map_or(&[], Vec::as_slice)
}

fn of_type<'a>(doc: &'a Value, key: &str, ty: &str) -> Vec<&'a Value> {
    list(doc, key).iter().filter(|x| x["type"] == ty).collect()
}

fn entities(doc: &Value, ty: &str) -> usize {
    of_type(doc, "entities", ty).len()
}

/// Property `p` of the entity with id `id`, as text.
fn prop_of(doc: &Value, id: &Value, p: &str) -> String {
    let e = list(doc, "entities")
        .iter()
        .find(|e| &e["id"] == id)
        .unwrap_or_else(|| panic!("no entity {id}"));
    match &e["properties"][p] {
        Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// The ends of every `rel` relation: property `s` of its source, `t` of its target.
fn ends(doc: &Value, rel: &str, s: &str, t: &str) -> Vec<(String, String)> {
    let mut v: Vec<_> = of_type(doc, "relations", rel)
        .iter()
        .map(|r| {
            (
                prop_of(doc, &r["source_id"], s),
                prop_of(doc, &r["target_id"], t),
            )
        })
        .collect();
    v.sort();
    v
}

/// The properties of the `rel` relation between the entities whose keys are `s` and `t`.
fn props(doc: &Value, rel: &str, s: (&str, &str), t: (&str, &str)) -> Value {
    of_type(doc, "relations", rel)
        .into_iter()
        .find(|r| {
            prop_of(doc, &r["source_id"], s.0) == s.1 && prop_of(doc, &r["target_id"], t.0) == t.1
        })
        .unwrap_or_else(|| panic!("no {rel} from {s:?} to {t:?}"))["properties"]
        .clone()
}

fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

fn warnings(doc: &Value) -> Vec<String> {
    list(&doc["meta"], "warnings")
        .iter()
        .map(|w| w.as_str().unwrap().to_string())
        .collect()
}

/// `(type, property, value, reason, rule)` of every held property.
fn held_properties(doc: &Value) -> BTreeSet<(String, String, String, String, String)> {
    let s = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_string);
    list(doc, "held")
        .iter()
        .filter(|h| h["kind"] == "property")
        .map(|h| {
            let d = &h["detail"];
            (
                s(&h["type"]),
                s(&d["property"]),
                s(if d["value"].is_null() {
                    &d["dropped"]
                } else {
                    &d["value"]
                }),
                s(&h["reason"]),
                s(&d["rule"]),
            )
        })
        .collect()
}

fn held(ty: &str, prop: &str, value: &str, reason: &str, rule: &str) -> [String; 5] {
    [ty, prop, value, reason, rule].map(str::to_string)
}

fn held_set(v: &[[String; 5]]) -> BTreeSet<(String, String, String, String, String)> {
    v.iter()
        .cloned()
        .map(|[a, b, c, d, e]| (a, b, c, d, e))
        .collect()
}

/// Every quote is in the text, at the char range it gives.
fn assert_quotes(doc: &Value, text: &str) {
    let chars: Vec<char> = text.chars().collect();
    for f in list(doc, "entities").iter().chain(list(doc, "relations")) {
        let provs = list(f, "provenance");
        assert!(!provs.is_empty(), "no source: {f}");
        for p in provs {
            let quote = p["evidence"].as_str().unwrap();
            let (s, e) = (
                p["char_start"].as_u64().unwrap() as usize,
                p["char_end"].as_u64().unwrap() as usize,
            );
            let at: String = chars[s..e].iter().collect();
            assert!(text.contains(quote), "quote {quote:?} is not in the source");
            assert!(
                at.contains(quote) || quote.contains(&at),
                "{quote:?} is not at {s}..{e} ({at:?})"
            );
        }
    }
}

/// What every reading of the enrollment table gives.
fn assert_enrollments(doc: &Value) {
    assert_eq!(entities(doc, "Student"), 2, "{doc}");
    assert_eq!(entities(doc, "Course"), 2, "{doc}");
    assert_eq!(list(doc, "entities").len(), 4);
    assert_eq!(
        ends(doc, "ENROLLED_IN", "student_id", "course_id"),
        pairs(&[("S1", "C1"), ("S1", "C2"), ("S2", "C1")])
    );
    assert_eq!(
        props(
            doc,
            "ENROLLED_IN",
            ("student_id", "S1"),
            ("course_id", "C1")
        ),
        json!({"grade": "A", "enrolled_on": "2026-03-01"})
    );
    assert_eq!(
        props(
            doc,
            "ENROLLED_IN",
            ("student_id", "S2"),
            ("course_id", "C1")
        ),
        json!({"grade": "C", "enrolled_on": "2026-03-02"})
    );
}

#[test]
fn junction_rows_become_relations() {
    for file in ["en.csv", "en.json", "en.md"] {
        for mode in ["strict", "hybrid"] {
            let doc = read(file, "enrolled.schema.yaml", mode);
            assert_enrollments(&doc);
            assert_eq!(warnings(&doc), Vec::<String>::new(), "{file} {mode}");
            assert!(list(&doc, "held").is_empty(), "{file} {mode}");
            assert_quotes(&doc, &fixture(file));
        }
    }

    // A course taken twice is one relation: the first row's values stay, the second's go
    // to `held` with the row that states them, and a row without a course is counted.
    let doc = read_text(
        "en.csv",
        "student_id,course_id,grade,enrolled_on,room\nS1,C1,D,2025-03-01,r1\nS1,C1,A,2026-03-01,r2\nS1,C1,A,2026-03-01,r2\nS2,,B,2026-03-01,r3\n",
        &fixture("enrolled.schema.yaml"),
        "strict",
    );
    assert_eq!(
        ends(&doc, "ENROLLED_IN", "student_id", "course_id"),
        pairs(&[("S1", "C1")])
    );
    assert_eq!(
        props(
            &doc,
            "ENROLLED_IN",
            ("student_id", "S1"),
            ("course_id", "C1")
        ),
        json!({"grade": "D", "enrolled_on": "2025-03-01"})
    );
    let h = held_properties(&doc);
    assert_eq!(
        h.iter()
            .map(|(ty, _, v, why, _)| (ty.as_str(), v.as_str(), why.as_str()))
            .collect::<Vec<_>>(),
        vec![
            ("ENROLLED_IN.enrolled_on", "2026-03-01", "conflict"),
            ("ENROLLED_IN.grade", "A", "conflict"),
        ]
    );
    assert!(list(&doc, "held")[0]["provenance"]["evidence"]
        .as_str()
        .unwrap()
        .starts_with("S1,C1,A,2026-03-01"));
    assert_eq!(
        warnings(&doc),
        vec![
            "table \"en.csv\": 1 of 4 rows name only one end of ENROLLED_IN, so they made no relation",
            "column \"room\" matches nothing in the schema",
        ]
    );

    // Keys named `id` are found behind their type's name.
    let doc = read_text(
        "en.csv",
        &fixture("en.csv"),
        &fixture("enrolled.schema.yaml")
            .replace("[student_id]", "[id]")
            .replace("{student_id:", "{id:")
            .replace("[course_id]", "[id]")
            .replace("{course_id:", "{id:"),
        "strict",
    );
    assert_eq!(
        ends(&doc, "ENROLLED_IN", "id", "id"),
        pairs(&[("S1", "C1"), ("S1", "C2"), ("S2", "C1")])
    );

    // `grade` is a property of the student and of the relation. A student id that repeats
    // says that a row is not a student, so the grade is the enrollment's.
    let doc = read_text(
        "en.csv",
        &fixture("en.csv"),
        &fixture("enrolled.schema.yaml").replace(
            "student_id: {type: string, required: true}",
            "student_id: {type: string, required: true}, grade: {type: string}",
        ),
        "strict",
    );
    assert_enrollments(&doc);
    assert!(list(&doc, "held").is_empty());

    // A junction relation is a finished fact, so a relation_count maximum holds the extra ones.
    let capped = format!(
        "{}constraints:\n  - {{kind: relation_count, target: Student, params: {{relation: ENROLLED_IN, max: 1}}}}\n",
        fixture("enrolled.schema.yaml")
    );
    let doc = read_text("en.csv", &fixture("en.csv"), &capped, "strict");
    assert_eq!(of_type(&doc, "relations", "ENROLLED_IN").len(), 2, "{doc}");
    let held_rel: Vec<_> = list(&doc, "held")
        .iter()
        .filter(|h| h["kind"] == "relation")
        .collect();
    assert_eq!(held_rel.len(), 1, "{doc}");
    assert_eq!(held_rel[0]["reason"], "conflict");
    assert_eq!(held_rel[0]["detail"]["code"], "CONSTRAINT_RELATION_COUNT");
}

#[test]
fn key_column_of_another_type() {
    for (file, schema, line_key) in [
        ("order_lines.csv", "order_lines.schema.yaml", "line_id"),
        // `order_id` is half of the line's key and the whole key of Order.
        (
            "order_lines_shared_key.csv",
            "order_lines_shared_key.schema.yaml",
            "line_no",
        ),
    ] {
        for mode in ["strict", "hybrid"] {
            let doc = read(file, schema, mode);
            assert_eq!(entities(&doc, "OrderLine"), 3, "{file}: {doc}");
            assert_eq!(entities(&doc, "Order"), 2, "{file}");
            assert_eq!(entities(&doc, "Product"), 2, "{file}");
            let (part_of, product) = if line_key == "line_id" {
                (
                    pairs(&[("L1", "O-1"), ("L2", "O-1"), ("L3", "O-2")]),
                    pairs(&[("L1", "A"), ("L2", "B"), ("L3", "A")]),
                )
            } else {
                (
                    pairs(&[("1", "O-1"), ("1", "O-2"), ("2", "O-1")]),
                    pairs(&[("1", "A"), ("1", "A"), ("2", "B")]),
                )
            };
            assert_eq!(ends(&doc, "PART_OF", line_key, "order_id"), part_of);
            assert_eq!(ends(&doc, "FOR_PRODUCT", line_key, "sku"), product);
            assert_eq!(warnings(&doc), Vec::<String>::new(), "{file} {mode}");
            assert_quotes(&doc, &fixture(file));
        }
    }
    let doc = read(
        "order_lines_shared_key.csv",
        "order_lines_shared_key.schema.yaml",
        "strict",
    );
    let line = of_type(&doc, "entities", "OrderLine")[0];
    assert_eq!(line["properties"]["order_id"], "O-1");
    assert_eq!(line["properties"]["unit_price"], 9.5);

    // Without a relation between the two types, the shared column is only the line's own.
    let doc = read_text(
        "t.csv",
        &fixture("order_lines_shared_key.csv"),
        &fixture("order_lines_shared_key.schema.yaml").replace(
            "  - {name: PART_OF, source: OrderLine, target: Order}\n",
            "",
        ),
        "strict",
    );
    assert_eq!(entities(&doc, "OrderLine"), 3);
    assert_eq!(entities(&doc, "Order"), 0);
}

const ASSIGNED: [(&str, &str); 3] = [("Ann", "Atlas"), ("Ann", "Borealis"), ("Bo", "Atlas")];

fn assert_assignments(doc: &Value) {
    assert_eq!(entities(doc, "User"), 2, "{doc}");
    assert_eq!(entities(doc, "Project"), 2, "{doc}");
    assert_eq!(
        ends(doc, "ASSIGNED_TO", "name", "title"),
        pairs(&ASSIGNED),
        "{doc}"
    );
    assert_eq!(
        props(doc, "ASSIGNED_TO", ("name", "Ann"), ("title", "Atlas")),
        json!({"role": "lead", "hours": 10.0})
    );
    for r in of_type(doc, "relations", "ASSIGNED_TO") {
        let p = &list(r, "provenance")[0];
        assert_eq!(p["file"], "assignments.csv", "{r}");
        assert!(fixture("project/assignments.csv").contains(p["evidence"].as_str().unwrap()));
    }
    assert_eq!(warnings(doc), Vec::<String>::new());
}

/// Students Ann and Bo enrolled in Math and Art, read from a database.
fn assert_school(doc: &Value, what: &str) {
    assert_eq!(entities(doc, "Student"), 2, "{what}");
    assert_eq!(entities(doc, "Course"), 2, "{what}");
    assert_eq!(entities(doc, "Enrollment"), 0, "{what}");
    assert_eq!(
        ends(doc, "ENROLLED_IN", "name", "title"),
        pairs(&[("Ann", "Art"), ("Ann", "Math"), ("Bo", "Math")]),
        "{what}"
    );
    assert_eq!(
        props(doc, "ENROLLED_IN", ("name", "Ann"), ("title", "Math")),
        json!({"grade": "A", "enrolled_on": "2026-03-01"}),
        "{what}"
    );
    assert!(
        !list(doc, "held")
            .iter()
            .any(|h| h["type"] == "Enrollment" || h["type"] == "HAS_STUDENT"),
        "{what}"
    );
    for r in of_type(doc, "relations", "ENROLLED_IN") {
        let p = &list(r, "provenance")[0];
        assert_eq!(p["sheet"], "enrollments", "{what}: {r}");
        let quote = p["evidence"].as_str().unwrap();
        let student = prop_of(doc, &r["source_id"], "student_id");
        let course = prop_of(doc, &r["target_id"], "course_id");
        assert!(
            quote.contains(&student) && quote.contains(&course),
            "{what}: {quote}"
        );
    }
}

fn sqlite_db(dir: &Path, sql: &str) {
    let st = Command::new("sqlite3")
        .current_dir(dir)
        .arg("school.sqlite")
        .arg(sql)
        .status()
        .expect("sqlite3 is installed");
    assert!(st.success());
}

#[test]
fn junction_across_files_and_databases() {
    let schema = format!("{DIR}/project.schema.yaml");
    let tmp = tempfile::tempdir().unwrap();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(tmp.path().join("p.zip")).unwrap());
    for f in ["assignments.csv", "projects.csv", "users.csv"] {
        zip.start_file(f, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(fixture(&format!("project/{f}")).as_bytes())
            .unwrap();
    }
    zip.finish().unwrap();
    for mode in ["strict", "hybrid"] {
        assert_assignments(&run_in(
            Path::new(DIR),
            &["project", "--merge", "--schema", &schema, "-m", mode],
        ));
        assert_assignments(&run_in(
            tmp.path(),
            &["p.zip", "--schema", &schema, "-m", mode],
        ));
    }

    let school = format!("{DIR}/school.schema.yaml");
    for sql in ["school.sql", "school_without_fk.sql"] {
        let db = tempfile::tempdir().unwrap();
        sqlite_db(db.path(), &fixture(sql));
        for mode in ["strict", "hybrid"] {
            assert_school(
                &read(sql, "school.schema.yaml", mode),
                &format!("{sql} {mode}"),
            );
            assert_school(
                &run_in(
                    db.path(),
                    &["school.sqlite", "--schema", &school, "-m", mode],
                ),
                &format!("{sql} as SQLite, {mode}"),
            );
        }
    }
    // A dump quotes the row and the line it stands on.
    let doc = read("school.sql", "school.schema.yaml", "strict");
    let quote = &list(of_type(&doc, "relations", "ENROLLED_IN")[0], "provenance")[0];
    assert_eq!(quote["evidence"], "('S1','C1','A','2026-03-01')");
    assert_eq!(quote["line"], 6);

    // Two relations fit: the rows stay in `held`, and the warning names both.
    let two = fixture("school.schema.yaml").replace("ENROLLED_IN", "TUTORS")
        + "  - {name: AUDITS, source: Student, target: Course, properties: {grade: {type: string}, enrolled_on: {type: date}}}\n";
    let doc = read_text("school.sql", &fixture("school.sql"), &two, "strict");
    assert!(list(&doc, "relations").is_empty());
    assert_eq!(of_type(&doc, "held", "Enrollment").len(), 3);
    assert!(
        warnings(&doc).contains(
            &"table \"enrollments\": 3 rows join Student and Course, but AUDITS and TUTORS both fit, so no relation was made"
                .to_string()
        ),
        "{:?}",
        warnings(&doc)
    );

    // Values a database row states twice, or in another type, are held like a table's.
    let sql = fixture("school.sql").replace(
        "('S2','C1','C','2026-03-02')",
        "('S1','C1','F','2026-02-30')",
    );
    let doc = read_text("school.sql", &sql, &fixture("school.schema.yaml"), "strict");
    assert_eq!(of_type(&doc, "relations", "ENROLLED_IN").len(), 2);
    let h = held_properties(&doc);
    assert!(h.iter().any(|(ty, p, v, why, rule)| ty == "ENROLLED_IN"
        && p == "enrolled_on"
        && v == "2026-02-30"
        && why == "schema_violation"
        && rule == "type"));
    assert!(h
        .iter()
        .any(|(ty, _, v, why, _)| ty == "ENROLLED_IN.grade" && v == "F" && why == "conflict"));
}

#[test]
fn relation_property_types_are_checked() {
    let expected = held_set(&[
        held(
            "ENROLLED_IN",
            "enrolled_on",
            "2026-02-30",
            "schema_violation",
            "type",
        ),
        held("ENROLLED_IN", "score", "n/a", "schema_violation", "type"),
    ]);
    let wide = fixture("scores.csv");
    let schema = fixture("scores.schema.yaml");
    // The same rows as a wide table, as a junction table and with type names as headers.
    let junction = "student_id,course_id,grade,enrolled_on,score\nS1,C1,A,2026-03-01,\"1,200.5\"\nS2,C1,B,2026-02-30,n/a\n";
    let named = junction.replace("student_id,course_id", "student,course");
    for (what, text) in [("wide", wide.as_str()), ("junction", junction)] {
        for mode in ["strict", "hybrid"] {
            let doc = read_text("scores.csv", text, &schema, mode);
            assert_eq!(
                ends(&doc, "ENROLLED_IN", "student_id", "course_id"),
                pairs(&[("S1", "C1"), ("S2", "C1")]),
                "{what} {mode}: {doc}"
            );
            assert_eq!(
                props(
                    &doc,
                    "ENROLLED_IN",
                    ("student_id", "S1"),
                    ("course_id", "C1")
                ),
                json!({"grade": "A", "enrolled_on": "2026-03-01", "score": 1200.5})
            );
            assert_eq!(
                props(
                    &doc,
                    "ENROLLED_IN",
                    ("student_id", "S2"),
                    ("course_id", "C1")
                ),
                json!({"grade": "B"})
            );
            assert_eq!(held_properties(&doc), expected, "{what} {mode}");
            assert!(
                warnings(&doc)
                    .iter()
                    .all(|w| !w.contains("matches nothing")),
                "{:?}",
                warnings(&doc)
            );
        }
    }
    // The wide row's name belongs to the student its key names.
    let doc = read_text("scores.csv", &wide, &schema, "strict");
    assert_eq!(entities(&doc, "Student"), 2);
    assert_eq!(
        ends(&doc, "ENROLLED_IN", "name", "title"),
        pairs(&[("Ann", "Math"), ("Bo", "Math")])
    );
    let doc = read_text(
        "scores.csv",
        &named,
        &schema.replace(", required: true", ""),
        "strict",
    );
    assert_eq!(of_type(&doc, "relations", "ENROLLED_IN").len(), 2, "{doc}");
    assert_eq!(held_properties(&doc), expected, "type names as headers");
    assert!(list(&doc, "relations")
        .iter()
        .any(|r| r["properties"]["score"] == 1200.5));
}

#[test]
fn ambiguous_junctions_are_reported() {
    let en = fixture("en.csv");
    let one = fixture("enrolled.schema.yaml");
    let two = format!(
        "{one}  - {{name: WAITLISTED_FOR, source: Student, target: Course, properties: {{grade: {{type: string}}, enrolled_on: {{type: date}}}}}}\n"
    );
    let both = "table \"t.csv\": 3 rows join Student and Course, but ENROLLED_IN and WAITLISTED_FOR both fit, so no relation was made";
    for mode in ["strict", "hybrid"] {
        let doc = read_text("t.csv", &en, &two, mode);
        assert_eq!(entities(&doc, "Student"), 2);
        assert_eq!(entities(&doc, "Course"), 2);
        assert!(list(&doc, "relations").is_empty(), "{doc}");
        assert!(
            warnings(&doc).contains(&both.to_string()),
            "{:?}",
            warnings(&doc)
        );
    }
    // The table's name settles it.
    for (name, rel) in [
        ("enrollments.csv", "ENROLLED_IN"),
        ("waitlist.csv", "WAITLISTED_FOR"),
    ] {
        let doc = read_text(name, &en, &two, "strict");
        assert_eq!(of_type(&doc, "relations", rel).len(), 3, "{name}");
        assert_eq!(list(&doc, "relations").len(), 3, "{name}");
        assert_eq!(warnings(&doc), Vec::<String>::new());
    }
    // So does a column only one of them declares.
    let doc = read_text(
        "t.csv",
        &en,
        &two.replace(
            "target: Course, properties: {grade: {type: string}, enrolled_on: {type: date}}}\n  - {name: W",
            "target: Course, properties: {grade: {type: string}, enrolled_on: {type: date}}}\n  - {name: X, source: Student, target: Student}\n  - {name: W",
        )
        .replace(
            "{name: WAITLISTED_FOR, source: Student, target: Course, properties: {grade: {type: string}, ",
            "{name: WAITLISTED_FOR, source: Student, target: Course, properties: {",
        ),
        "strict",
    );
    assert_eq!(of_type(&doc, "relations", "ENROLLED_IN").len(), 3);

    // Both types are keyed by `id`: the column names neither.
    let shared = "entity_types:
  - {name: Student, key: [id], properties: {id: {type: string}, age: {type: integer}}}
  - {name: Course, key: [id], properties: {id: {type: string}, room: {type: string}}}
relation_types:
  - {name: ENROLLED_IN, source: Student, target: Course}
";
    let doc = read_text("t.csv", "id,note\nS1,x\nS2,y\n", shared, "strict");
    assert!(list(&doc, "entities").is_empty(), "{doc}");
    assert!(list(&doc, "relations").is_empty());
    let w = warnings(&doc);
    assert!(
        w.contains(
            &"column \"id\" matches nothing in the schema (it fits Student.id and Course.id equally, so it was left out)"
                .to_string()
        ),
        "{w:?}"
    );
    assert!(
        w.contains(&"table \"t.csv\": 2 of 2 rows produced no entity or relation".to_string()),
        "{w:?}"
    );

    // Two columns of one type: nothing says who follows whom.
    let follows = "entity_types:
  - {name: User, key: [user_id], properties: {user_id: {type: string}}}
relation_types:
  - {name: FOLLOWS, source: User, target: User, properties: {since: {type: date}}}
";
    let rows = "follower_id,followee_id,since\nU1,U2,2026-01-01\nU2,U3,2026-01-02\n";
    let doc = read_text("t.csv", rows, follows, "strict");
    assert!(list(&doc, "relations").is_empty(), "{doc}");
    let w = warnings(&doc);
    assert!(
        w.iter()
            .any(|w| w.starts_with("table \"t.csv\": 2 rows") && w.contains("FOLLOWS")),
        "{w:?}"
    );
    // An alias on the relation names its target column.
    let doc = read_text(
        "t.csv",
        rows,
        &follows.replace("target: User,", "target: User, aliases: [followee],"),
        "strict",
    );
    assert_eq!(
        ends(&doc, "FOLLOWS", "user_id", "user_id"),
        pairs(&[("U1", "U2"), ("U2", "U3")])
    );
    assert_eq!(
        props(&doc, "FOLLOWS", ("user_id", "U1"), ("user_id", "U2")),
        json!({"since": "2026-01-01"})
    );
    assert_eq!(warnings(&doc), Vec::<String>::new());

    // A declared entity comes before the relation: each row is an Enrollment.
    let declared = format!(
        "{}  - {{name: OF_STUDENT, source: Enrollment, target: Student}}\n  - {{name: OF_COURSE, source: Enrollment, target: Course}}\n",
        one.replace(
            "relation_types:",
            "  - {name: Enrollment, key: [student_id, course_id], properties: {student_id: {type: string}, course_id: {type: string}, grade: {type: string}}}\nrelation_types:",
        )
        .replace("ENROLLED_IN, source: Student, target: Course", "TEACHES, source: Course, target: Course")
    );
    let doc = read_text("en.csv", &en, &declared, "strict");
    assert_eq!(entities(&doc, "Enrollment"), 3, "{doc}");
    assert_eq!(entities(&doc, "Student"), 2);
    assert_eq!(entities(&doc, "Course"), 2);
    assert_eq!(
        ends(&doc, "OF_STUDENT", "grade", "student_id"),
        pairs(&[("A", "S1"), ("B", "S1"), ("C", "S2")])
    );
    assert_eq!(
        ends(&doc, "OF_COURSE", "grade", "course_id"),
        pairs(&[("A", "C1"), ("B", "C2"), ("C", "C1")])
    );
}

#[tokio::test]
async fn server_reads_junction_tables() {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt as _;
    use ontology_engine::api::{http, OntologyEngine};
    use ontology_engine::config::EngineConfig;
    use tower::ServiceExt as _;

    let engine = std::sync::Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let app = http::router(engine);
    let schema: Value = serde_yaml::from_str(&fixture("enrolled.schema.yaml")).unwrap();
    for mode in ["strict", "hybrid"] {
        let options = json!({
            "provider": {"name": "offline"},
            "schema_mode": mode,
            "ontology_schema": schema,
        });
        let b = "OA271BOUNDARY";
        let body = format!(
            "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"en.csv\"\r\n\
             Content-Type: text/csv\r\n\r\n{}\r\n--{b}\r\n\
             Content-Disposition: form-data; name=\"options\"\r\n\
             Content-Type: application/json\r\n\r\n{options}\r\n--{b}--\r\n",
            fixture("en.csv")
        );
        let req = Request::builder()
            .method("POST")
            .uri("/v1/ontology/extract")
            .header("content-type", format!("multipart/form-data; boundary={b}"))
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        assert_enrollments(&doc);
        assert_eq!(doc["meta"]["ai_calls"], 0);
    }
}

#[test]
fn large_junction_table_is_linear() {
    let schema = fixture("enrolled.schema.yaml");
    for rows in [20_000usize, 40_000] {
        // 50 courses a student, 200 courses in all: no pair twice.
        let mut csv = String::from("student_id,course_id,grade,enrolled_on\n");
        for i in 0..rows {
            let (s, c) = (i / 50, (i / 50 + i % 50) % 200);
            csv.push_str(&format!("S{s:05},C{c:03},A,2026-03-01\n"));
        }
        let started = std::time::Instant::now();
        let doc = read_text("en.csv", &csv, &schema, "strict");
        // Logged only: a time limit would make the test fail on a busy machine.
        println!("{rows} rows read in {} ms", started.elapsed().as_millis());
        assert_eq!(of_type(&doc, "relations", "ENROLLED_IN").len(), rows);
        assert_eq!(entities(&doc, "Student"), rows / 50);
        assert_eq!(entities(&doc, "Course"), 200);
        assert_eq!(warnings(&doc), Vec::<String>::new());
    }
}
