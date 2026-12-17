//! `schema --ogs --warnings <page.md>` lists what the Neo4j OGS model cannot express, as
//! ohi.dev lists it under "Not imported", for Meta Ontology Lean's `meta-ontology
//! conversion <original> <converted> --warnings <page.md>` (MOL-120, `dd9032f4`). Every
//! item is named (no "and N more"), and each starts with the term its rule is about, so
//! MOL matches every lost rule to a warning. Expected lines are written out by hand from
//! the fixtures. Offline, no API key.
//!
//! On W3C PROV-O (`tests/fixtures/ogs/prov-o.ttl`) MOL 171c413 reported for this page and
//! the model printed beside it: 104 of 176 original rules preserved, 71 lost, 0 not
//! warned (ohi's OGS conversion: 66 lost, 52 not warned).

use std::path::{Path, PathBuf};
use std::process::Command;

const HEADING: &str = "## Not imported into Neo4j OGS";
const SENTENCE: &str = "What the conversion into Neo4j OGS could not express. Neo4j has no field for these rules, so they are kept only under `extensions.custom.ontology_anything`, which OGS readers skip. A node property is no domain in OGS, and a `Source axiom not read` line names a rule of the source file that the schema could not hold.";

fn root(p: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(p)
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oa-ogs-warn-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `schema <file> --ogs --warnings <dir>/page.md`: (the page, stderr, the model).
fn convert(file: &Path, dir: &Path) -> (String, String, String) {
    let page = dir.join("page.md");
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("RUST_LOG")
        .arg("schema")
        .arg(file)
        .args(["--ogs", "--warnings"])
        .arg(&page)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{}: {stderr}", file.display());
    (
        std::fs::read_to_string(&page).expect("page written"),
        stderr,
        String::from_utf8(out.stdout).unwrap(),
    )
}

/// The page's list lines (`- Title (N items): ...`).
fn lines(page: &str) -> Vec<&str> {
    page.lines().filter(|l| l.starts_with("- ")).collect()
}

/// A list line as MOL's `parseOhiWarnings` reads it: title, stated count, items.
fn parse(line: &str) -> (String, usize, Vec<String>) {
    let body = line.strip_prefix("- ").unwrap();
    let (head, rest) = body.split_once("): ").expect("Title (N items): items");
    let (title, count) = head.rsplit_once(" (").unwrap();
    let n: usize = count
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .expect("a count");
    let items: Vec<String> = rest.split("; ").map(str::to_string).collect();
    (title.to_string(), n, items)
}

#[test]
fn each_rule_kind_ogs_cannot_hold_is_a_named_line() {
    let dir = scratch("rules");
    let (page, stderr, _) = convert(&root("tests/fixtures/ogs/rules.schema.yaml"), &dir);
    assert_eq!(
        page,
        format!(
            "{HEADING}\n\n{SENTENCE}\n\n\
- Subproperty (1 item): KNOWS_WELL: subproperty of KNOWS\n\
- Inverse relationship types (1 item): CHILD_OF: inverse of PARENT_OF\n\
- Property chain (1 item): GRANDPARENT_OF: PARENT_OF o PARENT_OF implies it\n\
- Disjoint node labels (2 items): Person: disjoint with Organization; Place: disjoint with Agent\n\
- Disjoint relationship types (1 item): KNOWS_WELL: disjoint with DISLIKES\n\
- Property domain (2 items): name: on Agent; name: on Place\n\
- Symmetric property axiom (1 item): KNOWS: symmetric\n"
        )
    );
    // Every stated count is the number of items named: nothing is cut short.
    for l in lines(&page) {
        let (title, n, items) = parse(l);
        assert_eq!(n, items.len(), "{title}");
        assert!(!items.iter().any(|i| i.starts_with("and ")), "{l}");
    }
    // The same list, one `warning:` line per kind.
    for want in [
        "warning: Neo4j OGS cannot express Subproperty (1): KNOWS_WELL: subproperty of KNOWS",
        "warning: Neo4j OGS cannot express Inverse relationship types (1): CHILD_OF: inverse of PARENT_OF",
        "warning: Neo4j OGS cannot express Property chain (1): GRANDPARENT_OF: PARENT_OF o PARENT_OF implies it",
        "warning: Neo4j OGS cannot express Disjoint node labels (2): Person: disjoint with Organization; Place: disjoint with Agent",
        "warning: Neo4j OGS cannot express Disjoint relationship types (1): KNOWS_WELL: disjoint with DISLIKES",
    ] {
        assert!(stderr.lines().any(|l| l == want), "missing {want:?} in\n{stderr}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn titles_carry_the_words_mol_reads_rule_kinds_from() {
    // MOL `warningKinds` checks a title's words in this order; each title must reach the
    // kind it lists before an earlier word claims it.
    let kinds = |t: &str| -> &'static str {
        let t = t.to_lowercase();
        let order: [(&str, &str); 16] = [
            ("annotation", "none"),
            ("chain", "chain"),
            ("inverse functional", "func"),
            ("functional", "func"),
            ("domain", "dom"),
            ("range", "rng"),
            ("cardinality", "card"),
            ("restriction", "restriction"),
            ("equivalent", "equivalent"),
            ("superclass", "sub"),
            ("subproperty", "subProp"),
            ("disjoint", "disj"),
            ("inverse", "inv"),
            ("individual", "individual"),
            ("value", "individual"),
            ("axiom", "any"),
        ];
        order
            .iter()
            .find(|(w, _)| t.contains(w))
            .map(|(_, k)| *k)
            .unwrap_or("none")
    };
    for (title, want) in [
        ("Subproperty", "subProp"),
        ("Inverse relationship types", "inv"),
        ("Property chain", "chain"),
        ("Disjoint node labels", "disj"),
        ("Disjoint relationship types", "disj"),
        ("Equivalent class", "equivalent"),
        ("Relationship count cardinality", "card"),
        ("Property domain", "dom"),
        ("Property value type range", "rng"),
        ("Allowed values", "individual"),
        ("Symmetric property axiom", "any"),
        ("Transitive property axiom", "any"),
        ("N-ary relationship roles axiom", "any"),
        ("Source axiom not read: owl:unionOf", "any"),
        (
            "Source axiom not read: rdfs:subClassOf superclass beyond the first",
            "sub",
        ),
    ] {
        assert_eq!(kinds(title), want, "{title}");
    }
}

#[test]
fn a_schema_ogs_holds_whole_writes_the_heading_only() {
    let dir = scratch("none");
    let schema = dir.join("plain.yaml");
    std::fs::write(
        &schema,
        "entity_types:\n  - {name: Person}\n  - {name: Team}\n\
         relation_types:\n  - {name: MEMBER_OF, source: Person, target: Team, cardinality: many_to_one}\n",
    )
    .unwrap();
    let (page, stderr, _) = convert(&schema, &dir);
    assert_eq!(page, format!("{HEADING}\n\n{SENTENCE}\n"));
    assert!(!stderr.contains("cannot express"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prov_o_lists_every_rule_ogs_loses_by_name() {
    let dir = scratch("prov");
    let (page, _, model) = convert(&root("tests/fixtures/ogs/prov-o.ttl"), &dir);
    let got: Vec<(String, usize, Vec<String>)> = lines(&page).into_iter().map(parse).collect();
    let line = |title: &str| -> &(String, usize, Vec<String>) {
        got.iter()
            .find(|(t, ..)| t == title)
            .unwrap_or_else(|| panic!("no {title} line in\n{page}"))
    };
    // The counts MOL's conversion found lost on this pair, each one named here.
    assert_eq!(line("Subproperty").1, 33);
    assert_eq!(line("Property chain").1, 13);
    assert_eq!(line("Disjoint node labels").1, 4);
    assert_eq!(
        line("Inverse relationship types").2,
        [
            "GENERATED: inverse of WAS_GENERATED_BY",
            "INFLUENCED: inverse of WAS_INFLUENCED_BY",
            "INVALIDATED: inverse of WAS_INVALIDATED_BY",
        ]
    );
    assert_eq!(
        line("Property domain").2,
        [
            "ended_at_time: on Activity",
            "started_at_time: on Activity",
            "generated_at_time: on Entity",
            "invalidated_at_time: on Entity",
            "value: on Entity",
            "at_time: on InstantaneousEvent",
        ]
    );
    // A class with two parents keeps one; the other is named, not dropped.
    assert_eq!(
        line("Source axiom not read: rdfs:subClassOf superclass beyond the first").2,
        [
            "End: subClassOf InstantaneousEvent",
            "Generation: subClassOf InstantaneousEvent",
            "Invalidation: subClassOf InstantaneousEvent",
            "Start: subClassOf InstantaneousEvent",
            "Usage: subClassOf InstantaneousEvent",
        ]
    );
    // A union domain or range goes by the property it belongs to.
    let unions = &line("Source axiom not read: owl:unionOf").2;
    for want in [
        "atLocation: domain unionOf ( Activity Agent Entity InstantaneousEvent )",
        "wasInfluencedBy: domain unionOf ( Activity Agent Entity )",
        "wasInfluencedBy: range unionOf ( Activity Agent Entity )",
    ] {
        assert!(
            unions.iter().any(|u| u == want),
            "{want} not in {unions:#?}"
        );
    }
    assert_eq!(
        line("Source axiom not read: rdfs:subPropertyOf of a property that is no relation, or a second parent").2,
        ["editorsDefinition: subPropertyOf definition"]
    );
    for (title, n, items) in &got {
        assert_eq!(*n, items.len(), "{title}");
    }
    // The model printed beside the page keeps what it lists in its extension.
    let model: serde_json::Value = serde_json::from_str(&model).unwrap();
    assert!(model["relationships"]
        .as_object()
        .unwrap()
        .values()
        .any(|r| r["extensions"]["custom"]["ontology_anything"]["subclass_of"].is_string()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_nary_relation_keeps_its_roles_in_ogs_and_lists_them() {
    let dir = scratch("nary");
    let (page, _, model) = convert(
        &root("tests/fixtures/linkml/prescription.linkml.yaml"),
        &dir,
    );
    assert!(page.lines().any(|l| l
        == "- N-ary relationship roles axiom (4 items): prescriber: role of Prescription with type Doctor; patient: role of Prescription with type Patient; drug: role of Prescription with type Drug; Prescription: roles prescriber (Doctor), patient (Patient), drug (Drug)"),
        "{page}");
    // Read back, the model gives the roles again.
    let back = dir.join("prescription.ogs.json");
    std::fs::write(&back, model).unwrap();
    let s = ontology_engine::cli::load_schema(&back).expect("OGS reads back");
    let rx = s
        .relation_types
        .iter()
        .find(|r| r.name == "Prescription")
        .unwrap();
    let names: Vec<(&str, &str)> = rx
        .roles
        .iter()
        .map(|r| (r.name.as_str(), r.role_type.as_str()))
        .collect();
    assert_eq!(
        names,
        [
            ("prescriber", "Doctor"),
            ("patient", "Patient"),
            ("drug", "Drug")
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn warnings_need_ogs() {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "schema",
            "tests/fixtures/ogs/rules.schema.yaml",
            "--warnings",
            "x.md",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--ogs"));
    assert!(!root("x.md").exists());
}
