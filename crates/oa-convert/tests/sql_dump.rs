//! SQL dumps keep their data: pg_dump `COPY ... FROM stdin` blocks, mysqldump extended
//! `INSERT`s and foreign keys declared inline or added later by `ALTER TABLE` become row
//! entities linked by their keys, each citing its own line and table. What cannot be
//! read is named in the warnings. Every input is a literal here; no files, no network.

use oa_convert::structured::{self, Kind};
use oa_convert::{Edge, Graph, Node};

fn read(sql: &str) -> Graph {
    structured::extract(sql, Kind::Sql, Some("dump.sql"))
        .expect("dump reads")
        .graph
}

fn of_kind<'a>(g: &'a Graph, kind: &str) -> Vec<&'a Node> {
    g.nodes.iter().filter(|n| n.kind == kind).collect()
}

fn names(g: &Graph, kind: &str) -> Vec<String> {
    let mut v: Vec<String> = of_kind(g, kind).iter().map(|n| n.name.clone()).collect();
    v.sort();
    v
}

fn named<'a>(g: &'a Graph, kind: &str, name: &str) -> &'a Node {
    g.nodes
        .iter()
        .find(|n| n.kind == kind && n.name == name)
        .unwrap_or_else(|| panic!("no {kind} {name:?} in {:?}", names(g, kind)))
}

fn edges<'a>(g: &'a Graph, kind: &str) -> Vec<&'a Edge> {
    g.edges.iter().filter(|e| e.kind == kind).collect()
}

/// `(from name, to name)` of every `kind` edge, sorted.
fn links(g: &Graph, kind: &str) -> Vec<(String, String)> {
    let name = |k: &str| g.nodes.iter().find(|n| n.key == k).unwrap().name.clone();
    let mut v: Vec<_> = edges(g, kind)
        .iter()
        .map(|e| (name(&e.from), name(&e.to)))
        .collect();
    v.sort();
    v
}

fn line(n: &Node) -> u32 {
    n.cites[0].at.line.expect("row cites a line")
}

/// pg_dump: definitions, then `COPY` blocks, then keys added by `ALTER TABLE ONLY`.
const PG_DUMP: &[&str] = &[
    "--",                                                                               // 1
    "-- PostgreSQL database dump",                                                      // 2
    "--",                                                                               // 3
    "SET statement_timeout = 0;",                                                       // 4
    "SET standard_conforming_strings = on;",                                            // 5
    "CREATE TABLE public.dept (",                                                       // 6
    "    id integer NOT NULL,",                                                         // 7
    "    name text",                                                                    // 8
    ");",                                                                               // 9
    "CREATE TABLE public.emp (",                                                        // 10
    "    id integer NOT NULL,",                                                         // 11
    "    name text,",                                                                   // 12
    "    dept_id integer,",                                                             // 13
    "    note text",                                                                    // 14
    ");",                                                                               // 15
    "COPY public.dept (id, name) FROM stdin;",                                          // 16
    "1\tR&D",                                                                           // 17
    "2\tSales",                                                                         // 18
    "\\.",                                                                              // 19
    "",                                                                                 // 20
    "COPY public.emp (id, name, dept_id, note) FROM stdin;",                            // 21
    "1\tKim\t1\t\\N",                                                                   // 22
    "2\tO'Brien\t2\tline\\tone; two",                                                   // 23
    "3\tLee\t\\N\tC:\\\\temp",                                                          // 24
    "\\.",                                                                              // 25
    "ALTER TABLE ONLY public.dept",                                                     // 26
    "    ADD CONSTRAINT dept_pkey PRIMARY KEY (id);",                                   // 27
    "ALTER TABLE ONLY public.emp",                                                      // 28
    "    ADD CONSTRAINT emp_dept_fk FOREIGN KEY (dept_id) REFERENCES public.dept(id);", // 29
];

/// mysqldump: backticks, inline `CONSTRAINT ... FOREIGN KEY`, extended `INSERT`s with
/// `\'` escapes and a `;` inside a value.
const MYSQL_DUMP: &[&str] = &[
    "-- MySQL dump 10.13  Distrib 8.0.36",      // 1
    "/*!40101 SET NAMES utf8mb4 */;",           // 2
    "DROP TABLE IF EXISTS `dept`;",             // 3
    "CREATE TABLE `dept` (",                    // 4
    "  `id` int NOT NULL AUTO_INCREMENT,",      // 5
    "  `name` varchar(50) DEFAULT NULL,",       // 6
    "  PRIMARY KEY (`id`)",                     // 7
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;", // 8
    "CREATE TABLE `emp` (",                     // 9
    "  `id` int NOT NULL,",                     // 10
    "  `name` varchar(50) DEFAULT NULL,",       // 11
    "  `dept_id` int DEFAULT NULL,",            // 12
    "  PRIMARY KEY (`id`),",                    // 13
    "  KEY `emp_dept_fk` (`dept_id`),",         // 14
    "  CONSTRAINT `emp_dept_fk` FOREIGN KEY (`dept_id`) REFERENCES `dept` (`id`)", // 15
    ") ENGINE=InnoDB;",                         // 16
    "LOCK TABLES `dept` WRITE;",                // 17
    "INSERT INTO `dept` VALUES (1,'R&D'),(2,_utf8mb4'Sales; Ops');", // 18
    "UNLOCK TABLES;",                           // 19
    "INSERT INTO `emp` VALUES (1,'Kim',1),",    // 20
    "(2,'O\\'Brien',2);",                       // 21
];

#[test]
fn pg_dump_copy_rows_become_entities_linked_by_alter_table_keys() {
    let g = read(&PG_DUMP.join("\n"));
    assert_eq!(names(&g, "Table"), ["dept", "emp"]);
    assert_eq!(names(&g, "Dept"), ["R&D", "Sales"]);
    assert_eq!(names(&g, "Emp"), ["Kim", "Lee", "O'Brien"]);
    // The foreign key comes only from the `ALTER TABLE` at the end.
    assert_eq!(links(&g, "REFERENCES"), [("emp".into(), "dept".into())]);
    assert_eq!(
        links(&g, "HAS_DEPT"),
        [
            ("Kim".to_string(), "R&D".to_string()),
            ("O'Brien".to_string(), "Sales".to_string())
        ]
    );

    let kim = named(&g, "Emp", "Kim");
    assert_eq!(line(kim), 22);
    assert_eq!(kim.cites[0].at.sheet.as_deref(), Some("emp"));
    assert_eq!(kim.cites[0].at.file.as_deref(), Some("dump.sql"));
    assert_eq!(kim.cites[0].quote, "1\tKim\t1\t\\N");
    assert_eq!(kim.props["id"], 1);
    assert_eq!(kim.props["dept_id"], 1);
    assert_eq!(kim.props["table"], "emp");
    assert!(
        !kim.props.contains_key("note"),
        "\\N is no value: {:?}",
        kim.props
    );

    let obrien = named(&g, "Emp", "O'Brien");
    assert_eq!(line(obrien), 23);
    assert_eq!(obrien.props["note"], "line\tone; two");
    let lee = named(&g, "Emp", "Lee");
    assert_eq!(line(lee), 24);
    assert_eq!(lee.props["note"], "C:\\temp");
    assert!(!lee.props.contains_key("dept_id"));

    let rd = named(&g, "Dept", "R&D");
    assert_eq!(
        (line(rd), rd.cites[0].at.sheet.as_deref()),
        (17, Some("dept"))
    );
    // The relation cites the row that holds the key.
    let e = edges(&g, "HAS_DEPT")
        .into_iter()
        .find(|e| e.from == kim.key)
        .unwrap();
    assert_eq!(e.to, rd.key);
    assert_eq!(e.cites[0].at.line, Some(22));
    assert!(g.warnings.is_empty(), "{:?}", g.warnings);
}

#[test]
fn mysqldump_extended_inserts_become_entities_with_inline_keys() {
    let g = read(&MYSQL_DUMP.join("\n"));
    assert_eq!(names(&g, "Table"), ["dept", "emp"]);
    assert_eq!(names(&g, "Dept"), ["R&D", "Sales; Ops"]);
    assert_eq!(names(&g, "Emp"), ["Kim", "O'Brien"]);
    assert_eq!(links(&g, "REFERENCES"), [("emp".into(), "dept".into())]);
    assert_eq!(
        links(&g, "HAS_DEPT"),
        [
            ("Kim".to_string(), "R&D".to_string()),
            ("O'Brien".to_string(), "Sales; Ops".to_string())
        ]
    );
    // The `KEY` index line is no column: three columns, so `VALUES` without a list fits.
    let emp = named(&g, "Table", "emp");
    assert_eq!(emp.props["columns"], "id, name, dept_id");
    // Each tuple of a multi-line `INSERT` cites the line it starts on.
    let kim = named(&g, "Emp", "Kim");
    let obrien = named(&g, "Emp", "O'Brien");
    assert_eq!((line(kim), line(obrien)), (20, 21));
    assert_eq!(kim.cites[0].quote, "(1,'Kim',1)");
    assert_eq!(obrien.cites[0].quote, "(2,'O\\'Brien',2)");
    assert_eq!(obrien.cites[0].at.sheet.as_deref(), Some("emp"));
    assert_eq!(line(named(&g, "Dept", "Sales; Ops")), 18);
    assert!(g.warnings.is_empty(), "{:?}", g.warnings);
}

#[test]
fn alter_table_foreign_key_alone_links_rows_and_names_rows_by_late_primary_key() {
    let sql = "CREATE TABLE teams (code text, city text);\n\
               CREATE TABLE players (pid int, team text);\n\
               INSERT INTO teams (code, city) VALUES ('T1', 'Seoul'), ('T2', 'Busan');\n\
               INSERT INTO players VALUES (7, 'T2'), (8, 'T1');\n\
               ALTER TABLE players ADD PRIMARY KEY (pid), ADD CONSTRAINT fk_team FOREIGN KEY (team) REFERENCES teams (code);\n";
    let g = read(sql);
    // `code` is a name column; players have none, so the key added later names them.
    assert_eq!(names(&g, "Team"), ["T1", "T2"]);
    assert_eq!(names(&g, "Player"), ["Player 7", "Player 8"]);
    assert_eq!(
        links(&g, "HAS_TEAM"),
        [
            ("Player 7".to_string(), "T2".to_string()),
            ("Player 8".to_string(), "T1".to_string())
        ]
    );
    assert_eq!(
        links(&g, "REFERENCES"),
        [("players".into(), "teams".into())]
    );
    assert_eq!(named(&g, "Table", "players").props["primary_key"], "pid");
    assert!(g.warnings.is_empty(), "{:?}", g.warnings);
}

#[test]
fn unmatched_foreign_key_values_are_warned() {
    let sql = "CREATE TABLE dept (id int PRIMARY KEY, name text);\n\
               CREATE TABLE emp (id int, name text, dept_id int REFERENCES dept(id));\n\
               INSERT INTO dept VALUES (1, 'R&D');\n\
               INSERT INTO emp VALUES (1, 'Kim', 1), (2, 'Park', 9), (3, 'Choi', 8);\n";
    let g = read(sql);
    assert_eq!(names(&g, "Emp"), ["Choi", "Kim", "Park"]);
    assert_eq!(
        links(&g, "HAS_DEPT"),
        [("Kim".to_string(), "R&D".to_string())]
    );
    assert_eq!(
        g.warnings,
        ["2 `emp`.`dept_id` value(s) match no `dept` row, so no HAS_DEPT relation (first at line 4: 9)"]
    );
}

#[test]
fn semicolons_escaped_quotes_and_dollar_bodies_keep_rows_apart() {
    let sql = "CREATE TABLE notes (id int, title text, body text);\n\
               CREATE FUNCTION touch() RETURNS trigger AS $$\n\
               BEGIN\n\
                 INSERT INTO audit VALUES (1, 'x;y');\n\
                 RETURN NEW;\n\
               END;\n\
               $$ LANGUAGE plpgsql;\n\
               INSERT INTO notes VALUES (1, 'a;b', 'it\\'s; fine'), (2, 'c''d', E'tab\\there');\n\
               -- INSERT INTO notes VALUES (3, 'commented out', '');\n\
               INSERT INTO notes (id, title) VALUES (4, '/* not a comment */');\n";
    let g = read(sql);
    assert_eq!(names(&g, "Function"), ["touch"]);
    assert_eq!(names(&g, "Note"), ["/* not a comment */", "a;b", "c'd"]);
    assert_eq!(named(&g, "Note", "a;b").props["body"], "it's; fine");
    assert_eq!(named(&g, "Note", "c'd").props["body"], "tab\there");
    assert_eq!(line(named(&g, "Note", "a;b")), 8);
    assert_eq!(line(named(&g, "Note", "/* not a comment */")), 10);
    // The `INSERT` inside the function body is code, not data.
    assert!(of_kind(&g, "Audit").is_empty());
    assert!(g.warnings.is_empty(), "{:?}", g.warnings);
}

#[test]
fn unreadable_statements_and_binary_values_are_counted_not_dropped_silently() {
    let sql = "CREATE TABLE files (id int, name text, data blob);\n\
               INSERT INTO files VALUES (1, 'a.png', X'89504E47'), (2, 'b.png', _binary 'PNG');\n\
               INSERT INTO files SELECT * FROM staging;\n\
               INSERT INTO ghost VALUES (1, 'nobody');\n\
               INSERT INTO files VALUES (3, 'short');\n\
               UPDATE files SET name = 'c.png' WHERE id = 1;\n\
               COPY files (id, name, data) FROM stdin WITH CSV;\n\
               5,e.png,\n\
               \\.\n";
    let g = read(sql);
    assert_eq!(names(&g, "File"), ["a.png", "b.png"]);
    assert!(!named(&g, "File", "a.png").props.contains_key("data"));
    assert_eq!(
        g.warnings,
        [
            "2 SQL data statement(s) could not be read and were skipped (first at line 3)",
            "1 row(s) skipped: inserted into a table with no known column list (first at line 4)",
            "1 row(s) skipped: value count differs from the column list (first at line 5)",
            "1 UPDATE/DELETE/MERGE statement(s) not applied to the rows (first at line 6)",
            "2 binary value(s) left out of row properties (first at line 2)",
        ]
    );
}

#[test]
fn schema_only_scripts_read_as_before() {
    let sql = "CREATE TABLE customers (\n  id INT PRIMARY KEY,\n  name TEXT NOT NULL\n);\n\
               CREATE TABLE orders (\n  id INT PRIMARY KEY,\n  customer_id INT REFERENCES customers(id)\n);\n\
               CREATE VIEW customer_orders AS\n  SELECT o.id, c.name FROM orders o JOIN customers c ON o.customer_id = c.id;\n";
    let g = read(sql);
    assert_eq!(names(&g, "Table"), ["customers", "orders"]);
    assert_eq!(names(&g, "View"), ["customer_orders"]);
    assert_eq!(
        links(&g, "REFERENCES"),
        [("orders".into(), "customers".into())]
    );
    assert_eq!(links(&g, "READS_FROM").len(), 2);
    assert_eq!(g.nodes.len(), 3);
    assert_eq!(line(named(&g, "Table", "orders")), 5);
    assert!(g.warnings.is_empty());
}

#[test]
fn every_insert_variant_reads_as_rows() {
    let sql = "CREATE TABLE flags (id int PRIMARY KEY, name text, on_flag boolean);\n\
               INSERT INTO flags VALUES (1, 'a', TRUE) ON CONFLICT (id) DO NOTHING;\n\
               REPLACE INTO flags VALUES (2, 'b', FALSE);\n\
               INSERT IGNORE INTO flags VALUES (3, 'c', NULL);\n\
               INSERT OR REPLACE INTO flags VALUES (4, 'd', 1) ON DUPLICATE KEY UPDATE name = 'x';\n\
               INSERT INTO public.flags OVERRIDING SYSTEM VALUE VALUES (5, 'e', true) RETURNING id;\n";
    let g = read(sql);
    assert_eq!(names(&g, "Flag"), ["a", "b", "c", "d", "e"]);
    assert_eq!(named(&g, "Flag", "a").props["on_flag"], true);
    assert_eq!(named(&g, "Flag", "b").props["on_flag"], false);
    assert!(!named(&g, "Flag", "c").props.contains_key("on_flag"));
    assert_eq!(line(named(&g, "Flag", "e")), 6);
    assert!(g.warnings.is_empty(), "{:?}", g.warnings);
}
