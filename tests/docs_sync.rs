//! Keeps the README, the agent skill, the How It Works figure and the benchmark
//! results page in step with the strategy the code actually runs by default.

use ontology_engine::pipeline::StrategyRegistry;
use ontology_engine::schema::ExtractionOptions;

fn read(path: &str) -> String {
    std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/").to_owned() + path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn default_strategy() -> String {
    let name = ExtractionOptions::default().extraction_strategy;
    let reg = StrategyRegistry::default();
    assert_eq!(reg.get("").unwrap().name(), name);
    name
}

/// The pages the README links to for the details it leaves out.
const GUIDES: [&str; 10] = [
    "docs/inputs.md",
    "docs/schemas.md",
    "docs/output-formats.md",
    "docs/how-it-works.md",
    "docs/extending.md",
    "docs/api.md",
    "docs/agents.md",
    "docs/integrations.md",
    "docs/benchmarks.md",
    "docs/development.md",
];

/// The text of one `## ` section (or `### ` when `start` is one) of a Markdown page, up to the
/// next heading of the same or a higher level.
fn section(doc: &str, start: &str) -> String {
    let level = start
        .trim_start_matches('\n')
        .split(' ')
        .next()
        .unwrap()
        .len();
    let rest = doc
        .split(start)
        .nth(1)
        .unwrap_or_else(|| panic!("no section {start:?}"));
    let (mut out, mut fence) = (String::new(), false);
    for line in rest.lines() {
        fence ^= line.starts_with("```");
        let hashes = line.chars().take_while(|c| *c == '#').count();
        if !fence && hashes > 0 && hashes <= level && line[hashes..].starts_with(' ') {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[test]
fn readme_names_the_default_strategy_everywhere() {
    let d = default_strategy();
    let readme = read("README.md");
    assert!(readme.contains(&format!("`{d}` by default")));
    assert!(readme.contains(&format!("the default `{d}` scores")));
    for page in std::iter::once("README.md").chain(GUIDES) {
        for (i, line) in read(page).lines().enumerate() {
            if let Some(rest) = line.split("\"extraction_strategy\": \"").nth(1) {
                let used = rest.split('"').next().unwrap();
                assert_eq!(used, d, "{page}:{} example uses {used}", i + 1);
            }
        }
    }
    assert!(read("docs/development.md").contains(&format!("# {d} (default)")));
    // The stage details live in docs/how-it-works.md, which the README links to.
    assert!(readme.contains("(docs/how-it-works.md)"));
    let readme = read("docs/how-it-works.md");
    assert!(readme.contains(&format!("the default `{d}` strategy")));
    assert!(readme.contains(&format!("alt=\"{d} pipeline")));
    if d == "grounded_v17" || d == "grounded_v16" || d == "grounded_v15" || d == "grounded_v14" {
        assert!(readme.contains("**Media consensus (VLM path).**"));
        assert!(readme.contains("transcript-only"));
        assert!(readme.contains("third hearing"));
        assert!(
            readme.contains("**Two-pass prose extraction, `closure_v5` & Stage-4 adjudication.**")
        );
        assert!(readme.contains("`closure_v5`"));
        assert!(readme.contains("**Graph hygiene, nested names & mention review.**"));
        assert!(readme.contains("`박씨의 딸` → `박`"));
        assert!(readme.contains("`Canada` inside `Liberal Party of Canada`"));
        assert!(readme.contains("`Engineer Ingrid Holm`"));
        assert!(readme.contains("**Jev Discourse Mode Router (Stage-5A).**"));
        if d == "grounded_v17" || d == "grounded_v16" {
            assert!(readme.contains(
                "**Mode-adaptive recall refinement & Dual-View Few-Shot CoT fusion (Stage-5B).**"
            ));
            assert!(readme.contains("Dual-View Diverse Extraction"));
            assert!(readme.contains("Sentence-Local Jev Fusion"));
        } else {
            assert!(readme.contains("**Mode-adaptive recall refinement (Stage-5B).**"));
        }
        if d == "grounded_v17" {
            assert!(readme.contains("Entity-First 2-Stage Contrastive"));
            assert!(readme.contains("Translate-and-Align"));
            assert!(readme.contains("3-View Coherent Consensus"));
        }
        assert!(readme.contains("**Jev Calibrated Entity Classifier (Stage-5C).**"));
        assert!(readme.contains(
            "**Locality filter, Jev Calibrated Relation Verifier & zero-UFR gate (Stage-5D/5E).**"
        ));
        assert!(readme.contains("google/gemini-3-flash-preview"));
        assert!(readme.contains("typesafe/jev-1.14"));
        assert!(readme.contains("scripts/next_version.sh"));
    } else if d == "grounded_v13" {
        assert!(readme.contains("**Pass 2: glean and critique.**"));
        assert!(readme.contains("`closure_v5`"));
        assert!(readme.contains("**Media consensus.**"));
        assert!(readme.contains("transcript-only"));
        assert!(readme.contains("third hearing"));
        assert!(readme.contains("**Graph hygiene.**"));
        assert!(readme.contains("`박씨의 딸` → `박`"));
        assert!(readme.contains("**Relation gleaning.**"));
        assert!(readme.contains("in the same sentence when one end is a person"));
        assert!(readme.contains("discourse component"));
        assert!(readme.contains("**Nested names, mention review & zero-UFR grounding gate.**"));
        assert!(readme.contains("`Canada` inside `Liberal Party of Canada`"));
        assert!(readme.contains("`Engineer Ingrid Holm`"));
        assert!(readme.contains("**Stage-4 adversarial evidence adjudication.**"));
        assert!(readme.contains(
            "**Stage-5 cross-family adjudication & calibrated logprob Decision Model.**"
        ));
        assert!(readme.contains("scripts/next_version.sh"));
    }
}

#[test]
fn skill_names_the_default_strategy() {
    let d = default_strategy();
    let skill = read("skills/ontology-anything/SKILL.md");
    assert!(skill.contains(&format!("The default strategy is `{d}`")));
    assert!(skill.contains(&format!("`{d}` by default")));
    if d == "grounded_v17" || d == "grounded_v16" || d == "grounded_v15" || d == "grounded_v14" {
        assert!(skill.contains("google/gemini-3-flash-preview"));
        assert!(skill.contains("typesafe/jev-1.14"));
        assert!(skill.contains("Jev Discourse Mode Router"));
        assert!(skill.contains("Recall\nRefinement") || skill.contains("Recall Refinement"));
        if d == "grounded_v17" || d == "grounded_v16" {
            assert!(skill.contains("Dual-View Few-Shot CoT"));
            assert!(skill.contains("Sentence-Local Jev fusion"));
        }
        if d == "grounded_v17" {
            assert!(skill.contains("Entity-First 2-Stage Contrastive"));
            assert!(skill.contains("Translate-and-Align"));
            assert!(skill.contains("3-View Coherent Consensus"));
        }
        assert!(skill.contains("Jev Entity Classifier"));
        assert!(
            skill.contains("Jev Relation\nVerifier") || skill.contains("Jev Relation Verifier")
        );
        assert!(skill.contains("low_agreement"));
        assert!(skill.contains("hygiene"));
        assert!(skill.contains("speech hearings"));
        assert!(skill.contains("transcript-only third hearing"));
        assert!(skill.contains("inside a longer extracted name"));
        assert!(skill.contains("leading person titles"));
        assert!(skill.contains("three consecutive sentences"));
    } else if d == "grounded_v13" {
        assert!(skill.contains("Pass 2"));
        assert!(skill.contains("low_agreement"));
        assert!(skill.contains("hygiene"));
        assert!(skill.contains("relation-gleaning"));
        assert!(skill.contains("share a sentence"));
        assert!(skill.contains("discourse component"));
        assert!(skill.contains("speech hearings"));
        assert!(skill.contains("transcript-only third hearing"));
        assert!(skill.contains("inside a longer extracted name"));
        assert!(skill.contains("leading title"));
        assert!(skill.contains("three consecutive sentences"));
        assert!(skill.contains("Stage-4 adversarial evidence adjudicator"));
        assert!(skill.contains("Stage-5 cross-family decision stage"));
        assert!(skill.contains("calibrated logprob Decision Model"));
    }
}

#[test]
fn how_it_works_figure_shows_the_default_strategy() {
    let d = default_strategy();
    let html = read("docs/how-it-works.html");
    assert!(html.contains(&format!("<h1>{d} <span>")));
    assert!(html.contains(&format!("(default strategy: {d})")));
    if d == "grounded_v17" || d == "grounded_v16" || d == "grounded_v15" || d == "grounded_v14" {
        for stage in [
            "Gemini 3 Flash · extract",
            "TypeSafe Jev · Decisions API",
            "closure_v5",
            "Mode-adaptive recall",
            "Graph hygiene",
            "source-ordered",
            "2nd hearing",
            "transcript-only 3rd hearing settles disputes",
            "Jev Entity &amp; Relation verify",
            "Pronouns, nested &amp; ungrounded go to held",
        ] {
            assert!(html.contains(stage), "figure lacks {stage}");
        }
        if d == "grounded_v17" || d == "grounded_v16" {
            assert!(
                html.contains("Dual-View Few-Shot CoT"),
                "figure lacks Dual-View Few-Shot CoT"
            );
            assert!(
                html.contains("Sentence-Local"),
                "figure lacks Sentence-Local"
            );
        }
        if d == "grounded_v17" {
            assert!(
                html.contains("Entity-First Contrastive"),
                "figure lacks Entity-First Contrastive"
            );
            assert!(
                html.contains("Translate-and-Align"),
                "figure lacks Translate-and-Align"
            );
        }
    } else if d == "grounded_v13" {
        for stage in [
            "Pass 1 · extract",
            "Pass 2 · glean &amp; critic",
            "closure_v5",
            "Graph hygiene",
            "source-ordered",
            "second hearing",
            "transcript-only 3rd hearing settles disputes",
            "Glean &amp; decide",
            "Stage-4/5 + logprob Decision Model",
            "Pronouns, nested &amp; ungrounded go to held",
        ] {
            assert!(html.contains(stage), "figure lacks {stage}");
        }
    }
    // The render script must screenshot the page at the size the page is laid out for.
    let script = read("scripts/render_how_it_works.sh");
    let size = html
        .split("html, body { width: ")
        .nth(1)
        .and_then(|s| s.split(';').nth(1))
        .and_then(|s| s.trim().strip_prefix("height: "))
        .and_then(|s| s.strip_suffix("px"))
        .expect("page height");
    assert!(script.contains(&format!("--window-size=1600,{size}")));
}

#[test]
fn benchmark_results_match_the_default_strategy_and_readme() {
    let d = default_strategy();
    let doc = read("docs/benchmark-results.md");
    assert!(doc.contains(&format!("**`{d}` (default)** | redocred")));
    assert!(doc.contains(
        "Verdict (`--compare --gold datasets/open/manifest.json --cassettes datasets/open/cassettes --check`)**: **PASS**"
    ));
    for (i, line) in doc.lines().enumerate() {
        if line.contains("` (default)") {
            assert!(
                line.contains(&format!("`{d}` (default)")),
                "docs/benchmark-results.md:{} marks another default",
                i + 1
            );
        }
        // Prose such as "default `grounded_v3` strategy" must name the current default too.
        for rest in line.split("default `").skip(1) {
            let named = rest.split('`').next().unwrap();
            if named.starts_with("grounded_v") || named.starts_with("map_reduce_v") {
                assert_eq!(
                    named,
                    d,
                    "docs/benchmark-results.md:{} names a stale default strategy",
                    i + 1
                );
            }
        }
    }

    for page in ["README.md", "docs/benchmarks.md"] {
        assert!(
            !read(page).contains("Accuracy, Quality Index & Cold-Cache Efficiency"),
            "{page} should not include the synthetic gold benchmark section"
        );
    }
}

/// `1234567.86` with 1 decimal -> "1,234,567.9"; with 0 decimals -> "1,234,568".
fn grouped(x: f64, decimals: usize) -> String {
    let s = format!("{x:.decimals$}");
    let (int, frac) = s
        .split_once('.')
        .map_or((s.as_str(), None), |(i, f)| (i, Some(f)));
    let mut out = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    match frac {
        Some(f) => format!("{out}.{f}"),
        None => out,
    }
}

#[test]
fn grouped_formats_like_the_docs() {
    assert_eq!(grouped(116323.62759, 1), "116,323.6");
    assert_eq!(grouped(21297549.84, 1), "21,297,549.8");
    assert_eq!(grouped(10501.0, 0), "10,501");
    assert_eq!(grouped(0.0, 0), "0");
}

/// The numbers on the README's first screen and in its chart are the recorded ones, for the
/// default strategy and for the `map_reduce_v1` baseline beside it.
#[test]
fn readme_headline_and_chart_quote_the_recorded_open_benchmark_results() {
    let d = default_strategy();
    let report: serde_json::Value =
        serde_json::from_str(&read("docs/open-benchmark.json")).unwrap();
    let row = |s: &str| {
        let rows = report["rows"].as_array().unwrap();
        let found = rows.iter().find(|r| r["strategy"] == s);
        found.unwrap_or_else(|| panic!("no row for {s}"))["by_category"].clone()
    };
    let f1 = |r: &serde_json::Value, cat: &str, metric: &str| {
        format!("{:.3}", r[cat][metric]["f1"].as_f64().unwrap())
    };
    let facts = |r: &serde_json::Value| {
        let sum = |k: &str| -> u64 {
            let cats = r.as_object().unwrap().values();
            cats.map(|c| c[k].as_u64().unwrap()).sum()
        };
        (sum("unsupported"), sum("output_facts"))
    };
    let (ours, base) = (row(&d), row("map_reduce_v1"));
    let ((bad, all), (bad0, all0)) = (facts(&ours), facts(&base));
    let all = grouped(all as f64, 0);

    let readme = read("README.md");
    let hero = readme.split("\n## ").next().unwrap();
    let shown = [
        ("redocred", "entities"),
        ("klue_ner", "entities"),
        ("redocred", "relations"),
    ];
    let cells = |r, bold: &str, pre: &str, post: &str| {
        shown.map(|(c, m)| format!("{pre}{bold}{}{bold}{post}", f1(r, c, m)))
    };
    let ours_line = format!(
        "| {} | **{bad}** of {all} |",
        cells(&ours, "**", "", " F1").join(" | ")
    );
    let base_line = format!(
        "| {} | baseline {:.2}% |",
        cells(&base, "", "baseline ", "").join(" | "),
        100.0 * bad0 as f64 / all0 as f64
    );
    assert!(hero.contains(&ours_line), "README hero lacks {ours_line}");
    assert!(hero.contains(&base_line), "README hero lacks {base_line}");
    assert!(
        hero.contains("(#benchmarks)</sub>"),
        "the hero links the details"
    );

    let summary = section(&readme, "\n## Benchmarks\n");
    for theme in ["light", "dark"] {
        let path = format!("docs/assets/benchmark-{theme}.svg");
        assert!(summary.contains(&path), "README Benchmarks lacks {path}");
        let svg = read(&path);
        let mut want = vec![format!("({d})"), format!(">of {all}<")];
        for r in [&ours, &base] {
            for cat in ["redocred", "klue_ner", "crossre", "redfm"] {
                want.push(format!(">{}<", f1(r, cat, "entities")));
                if !r[cat]["relations"].is_null() {
                    want.push(format!(">{}<", f1(r, cat, "relations")));
                }
            }
        }
        for w in want {
            assert!(
                svg.contains(&w),
                "{path} lacks {w}: run scripts/render_benchmark_chart.py"
            );
        }
    }
}

/// `docs/open-benchmark.json` records the deterministic public-benchmark metrics; the README
/// summary, `docs/benchmarks.md` (`## Public Benchmarks`) and `docs/benchmark-results.md`
/// (`## 0-open. Public Benchmarks`) must quote those exact numbers for the default strategy.
#[test]
fn docs_quote_the_recorded_open_benchmark_results() {
    let d = default_strategy();
    let report: serde_json::Value = serde_json::from_str(&read("docs/open-benchmark.json"))
        .unwrap_or_else(|e| panic!("docs/open-benchmark.json: {e}"));
    let row = report["rows"]
        .as_array()
        .expect("rows array")
        .iter()
        .find(|r| r["strategy"].as_str() == Some(d.as_str()))
        .unwrap_or_else(|| panic!("docs/open-benchmark.json has no row for {d}"));
    let by_cat = &row["by_category"];
    let f3 = |v: &serde_json::Value| format!("{:.3}", v.as_f64().expect("f64 metric"));

    // The README sums the default row up: entity and relation F1 per benchmark.
    let summary = section(&read("README.md"), "\n## Benchmarks\n");
    for (label, cat) in [
        ("Re-DocRED", "redocred"),
        ("KLUE-NER", "klue_ner"),
        ("CrossRE", "crossre"),
        ("RED-FM", "redfm"),
    ] {
        let row = summary
            .lines()
            .find(|l| l.starts_with(&format!("| {label} (")))
            .unwrap_or_else(|| panic!("README Benchmarks has no {label} row"));
        let cells: Vec<&str> = row.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(
            cells[1],
            f3(&by_cat[cat]["entities"]["f1"]),
            "README {label} entity F1"
        );
        let rel = &by_cat[cat]["relations"]["f1"];
        let want_rel = if rel.is_null() {
            "—".to_string()
        } else {
            f3(rel)
        };
        assert_eq!(cells[2], want_rel, "README {label} relation F1");
    }
    assert!(summary.contains(&format!(
        "${:.6} per document",
        row["cost_usd_per_doc"].as_f64().unwrap()
    )));

    // Verify docs/benchmarks.md `## Public Benchmarks` table row for the default strategy.
    let readme_open = section(&read("docs/benchmarks.md"), "\n## Public Benchmarks");
    let readme_row = readme_open
        .lines()
        .find(|l| l.starts_with('|') && l.contains(&format!("**`{d}` (default)**")))
        .unwrap_or_else(|| {
            panic!("docs/benchmarks.md public benchmark table has no default row for {d}")
        });
    let cells: Vec<&str> = readme_row.split('|').map(str::trim).collect();
    assert!(
        cells.len() >= 12,
        "unexpected docs/benchmarks.md public benchmark row layout: {readme_row}"
    );
    let expected_cols = [
        (
            2,
            "Re-DocRED Ent F1",
            f3(&by_cat["redocred"]["entities"]["f1"]),
        ),
        (
            3,
            "Re-DocRED Rel F1",
            f3(&by_cat["redocred"]["relations"]["f1"]),
        ),
        (
            4,
            "KLUE-NER Ent F1",
            f3(&by_cat["klue_ner"]["entities"]["f1"]),
        ),
        (
            5,
            "CrossRE Ent F1",
            f3(&by_cat["crossre"]["entities"]["f1"]),
        ),
        (
            6,
            "CrossRE Rel F1",
            f3(&by_cat["crossre"]["relations"]["f1"]),
        ),
        (7, "RED-FM Ent F1", f3(&by_cat["redfm"]["entities"]["f1"])),
        (8, "RED-FM Rel F1", f3(&by_cat["redfm"]["relations"]["f1"])),
    ];
    for (idx, label, want) in expected_cols {
        assert!(
            cells[idx].contains(&want),
            "docs/benchmarks.md {label} for {d} is `{}`, docs/open-benchmark.json says `{want}`",
            cells[idx]
        );
    }
    let want_relaxed = format!(
        "{} / {} / {} / {}",
        f3(&by_cat["redocred"]["entities_relaxed"]["f1"]),
        f3(&by_cat["klue_ner"]["entities_relaxed"]["f1"]),
        f3(&by_cat["crossre"]["entities_relaxed"]["f1"]),
        f3(&by_cat["redfm"]["entities_relaxed"]["f1"]),
    );
    let relaxed_plain = cells[9].replace("**", "");
    assert!(
        relaxed_plain.contains(&want_relaxed),
        "docs/benchmarks.md Relaxed Ent F1 for {d} is `{}`, docs/open-benchmark.json says `{want_relaxed}`",
        cells[9]
    );
    let mut total_unsupported = 0u64;
    let mut total_facts = 0u64;
    for cat in ["redocred", "klue_ner", "crossre", "redfm"] {
        total_unsupported += by_cat[cat]["unsupported"].as_u64().expect("unsupported");
        total_facts += by_cat[cat]["output_facts"].as_u64().expect("output_facts");
    }
    let combined_ufr = format!(
        "{:.2}%",
        (total_unsupported as f64 / total_facts.max(1) as f64) * 100.0
    );
    let ko_ufr = format!(
        "{:.2}% KO",
        by_cat["klue_ner"]["ufr"].as_f64().expect("klue ufr") * 100.0
    );
    assert!(
        cells[10].contains(&combined_ufr) && cells[10].contains(&ko_ufr),
        "docs/benchmarks.md Unsupported facts for {d} is `{}`, expected `{combined_ufr}` and `{ko_ufr}`",
        cells[10]
    );
    let want_cost = format!("${:.6}", row["cost_usd_per_doc"].as_f64().expect("cost"));
    assert!(
        cells[11].contains(&want_cost),
        "docs/benchmarks.md AI cost / doc for {d} is `{}`, docs/open-benchmark.json says `{want_cost}`",
        cells[11]
    );

    // Verify docs/benchmark-results.md `## 0-open. Public Benchmarks` table rows for the default strategy.
    let doc = read("docs/benchmark-results.md");
    let open_section = doc
        .split("## 0-open. Public Benchmarks")
        .nth(1)
        .and_then(|s| s.split("\n## 1. ").next())
        .expect("docs/benchmark-results.md ## 0-open. Public Benchmarks section");
    for cat in ["redocred", "klue_ner", "crossre", "redfm"] {
        let cell = &by_cat[cat];
        let line = open_section
            .lines()
            .find(|l| {
                l.starts_with('|')
                    && l.contains(&format!("**`{d}` (default)**"))
                    && l.contains(&format!("| {cat} |"))
            })
            .unwrap_or_else(|| {
                panic!("docs/benchmark-results.md section 0-open lacks row for {d} / {cat}")
            });
        let cols: Vec<&str> = line.split('|').map(str::trim).collect();
        assert!(
            cols.len() >= 7,
            "unexpected section 0-open row layout for {cat}: {line}"
        );
        let want_ent = format!(
            "{} / {} / {}",
            f3(&cell["entities"]["precision"]),
            f3(&cell["entities"]["recall"]),
            f3(&cell["entities"]["f1"]),
        );
        assert!(
            cols[3].contains(&want_ent),
            "section 0-open {cat} Entity P/R/F1 is `{}`, expected `{want_ent}`",
            cols[3]
        );
        let want_rel_ent = f3(&cell["entities_relaxed"]["f1"]);
        assert!(
            cols[4].contains(&want_rel_ent),
            "section 0-open {cat} Relaxed Entity F1 is `{}`, expected `{want_rel_ent}`",
            cols[4]
        );
        if cell["relations"].is_null() {
            assert_eq!(
                cols[5], "—",
                "section 0-open {cat} Relation P/R/F1 should be —"
            );
        } else {
            let want_rel = format!(
                "{} / {} / {}",
                f3(&cell["relations"]["precision"]),
                f3(&cell["relations"]["recall"]),
                f3(&cell["relations"]["f1"]),
            );
            assert!(
                cols[5].contains(&want_rel),
                "section 0-open {cat} Relation P/R/F1 is `{}`, expected `{want_rel}`",
                cols[5]
            );
        }
        let want_ufr_pct = format!("{:.3}%", cell["ufr"].as_f64().expect("ufr") * 100.0);
        let want_ufr_frac = format!(
            "({} / {})",
            cell["unsupported"].as_u64().expect("unsupported"),
            grouped(cell["output_facts"].as_f64().expect("output_facts"), 0),
        );
        assert!(
            cols[6].contains(&want_ufr_pct) && cols[6].contains(&want_ufr_frac),
            "section 0-open {cat} UFR is `{}`, expected `{want_ufr_pct}` and `{want_ufr_frac}`",
            cols[6]
        );
    }
}

/// The Ontology Trilogy opens the README on purpose, and the sections that sell the
/// project stay: a 2026-12 trim moved the first to the end and dropped the others.
#[test]
fn readme_opens_with_the_trilogy_and_keeps_its_selling_sections() {
    let readme = read("README.md");
    let sections: Vec<&str> = readme
        .lines()
        .filter_map(|l| l.strip_prefix("## "))
        .collect();
    assert_eq!(sections[..2], ["The Ontology Trilogy", "Highlights"]);
    for want in ["Swap anything", "Works with the trilogy", "Benchmarks"] {
        assert!(sections.contains(&want), "README lost the {want} section");
    }
    let first_link = readme
        .lines()
        .find(|l| l.starts_with('[') && !l.starts_with("[!") && l.contains("](#"))
        .expect("README navigation");
    assert!(first_link.starts_with("[Trilogy](#the-ontology-trilogy)"));
    let highlights = section(&readme, "\n## Highlights\n");
    let rows = highlights.lines().filter(|l| l.starts_with("| **")).count();
    assert!(rows >= 8, "README Highlights has only {rows} rows");
    for limit in ["**Known limits.**", "held-out"] {
        assert!(section(&readme, "\n## Benchmarks\n").contains(limit));
    }
}

/// The badge row stays one line of static badges: no live CI status (it shows
/// "failing" whenever a run breaks) and no benchmark number that can go stale.
#[test]
fn readme_badges_fit_on_one_line() {
    let readme = read("README.md");
    let rows: Vec<&str> = readme
        .lines()
        .filter(|l| l.contains("img.shields.io"))
        .collect();
    assert_eq!(rows.len(), 1, "README badges must sit on one line");
    let row = rows[0];
    for badge in [
        "badge/Rust",
        "HTTP%20%2B%20gRPC",
        "Audio%20%C2%B7%20Video",
        "License-Apache",
    ] {
        assert!(row.contains(badge), "badge row is missing {badge}");
    }
    for banned in ["workflow/status", "Unsupported%20facts"] {
        assert!(!row.contains(banned), "badge row must not show {banned}");
    }
}

/// The README header and the PRD goal say in one sentence which inputs Rust
/// reads with zero model calls and that only facts found in the source stay,
/// so neither reads as if every input went through a model.
#[test]
fn readme_and_prd_state_the_deterministic_first_positioning() {
    let readme = read("README.md");
    let header = readme
        .split("<div align=\"center\">")
        .nth(1)
        .and_then(|s| s.split("</div>").next())
        .expect("README centered header block");
    let line = "Reads what it can with zero model calls, sends the rest to an LLM, \
                and keeps only the facts it finds in the source.";
    assert!(header.contains(line), "README header misses: {line}");
    for fact in [
        "provenance for every fact",
        "stateless Rust microservice",
        "video",
    ] {
        assert!(header.contains(fact), "README header lost: {fact}");
    }

    let prd = read("docs/prd/어떤-데이터든-간에-온톨로지로-만드는-엔진-만들기.md");
    let goal = prd
        .split("### 목표")
        .nth(1)
        .and_then(|s| s.lines().find(|l| l.starts_with("**")))
        .expect("PRD goal sentence");
    assert!(
        goal.contains("모델 없이 읽을 수 있는 데이터는 Rust가 결정론적으로 읽고"),
        "PRD goal misses the deterministic-first sentence: {goal}"
    );
    assert!(
        !goal.contains("AI 모델을 활용해"),
        "PRD goal still implies every input goes through an AI model: {goal}"
    );
}

#[test]
fn docs_describe_schema_driven_extraction_and_model_choice() {
    let readme = read("docs/schemas.md") + &read("docs/api.md");
    let skill = read("skills/ontology-anything/SKILL.md");
    for doc in [&readme, &skill] {
        for kind in ontology_engine::schema::ConstraintKind::NAMES {
            assert!(
                doc.contains(kind),
                "constraint kind `{kind}` is not documented"
            );
        }
        for card in ["one_to_one", "one_to_many", "many_to_one", "many_to_many"] {
            assert!(doc.contains(card), "cardinality `{card}` is not documented");
        }
        assert!(doc.contains("schema_violation"));
        assert!(doc.contains("--pin-models"));
        // A declared `unit` converts values or holds them with rule `unit`.
        assert!(doc.contains("rule `unit`") || doc.contains("rule: unit"));
        assert!(doc.contains("`Weight (g)`") && doc.contains("`(단위: g)`"));
    }
    assert!(readme.contains("## Your schema, your model"));
    assert!(read("README.md").contains("(docs/schemas.md)"));
    assert!(readme.contains("**schema-driven path**"));
    assert!(readme.contains("decisions_enabled = false"));
    assert!(readme.contains("OPENROUTER_DECISION_MODEL=off"));
    assert!(readme.contains("\"provider\": {\"model\": ...}"));

    // The configuration excerpt and the example file parse into the engine's config.
    let example: ontology_engine::config::EngineConfig =
        toml::from_str(&read("config.example.toml")).unwrap();
    let defaults = ontology_engine::config::OpenRouterConfig::default();
    assert_eq!(
        example.provider.openrouter.decision_model,
        defaults.decision_model
    );
    assert!(example.provider.openrouter.decisions_enabled);
    assert!(readme.contains(&format!("decision_model = \"{}\"", defaults.decision_model)));
}

/// Every output format, listed so that adding an `OutputFormat` variant fails to compile
/// here until the README's Outputs table and the swap guide name it too.
fn every_output_format() -> [ontology_engine::schema::OutputFormat; 7] {
    use ontology_engine::schema::OutputFormat::*;
    let all = [
        PropertyGraph,
        JsonLd,
        AutoOntologyMcp,
        Turtle,
        Neo4jCsv,
        GraphMl,
        Mermaid,
    ];
    for f in all {
        match f {
            PropertyGraph | JsonLd | AutoOntologyMcp | Turtle | Neo4jCsv | GraphMl | Mermaid => {}
        }
    }
    all
}

#[test]
fn readme_sells_swappable_algorithms_and_formats() {
    let readme = read("README.md");
    assert!(readme.contains("(docs/extending.md)"));
    let swap = section(&read("docs/extending.md"), "\n## Swap Anything\n");
    let readme_swap = section(&readme, "\n## Swap anything\n");
    let format_row = section(&readme, "\n## Outputs\n");
    let formats_doc = read("docs/output-formats.md");

    // The built-in count and the default stay true as versions ship.
    let builtin = StrategyRegistry::default().names().len();
    let count = format!("{builtin} built-in");
    assert!(
        readme_swap.contains(&count),
        "README Swap anything should say {count}"
    );
    assert!(swap.contains(&count), "Swap Anything should say {count}");
    let d = default_strategy();
    assert!(readme_swap.contains(&format!("`{d}` by default")));
    assert!(swap.contains(&format!("{d} (default)")));

    for f in every_output_format() {
        let name = f.as_str();
        assert!(
            swap.contains(&format!("`{name}`")),
            "Swap Anything misses {name}"
        );
        assert!(
            format_row.contains(&format!("| `{name}` |")),
            "README Outputs misses {name}"
        );
        assert!(formats_doc.contains(&format!("| `{name}` |")));
    }
    for flag in ["--strategy ./my_algo.py", "-f json_ld", "default_strategy"] {
        assert!(swap.contains(flag), "Swap Anything misses {flag}");
    }
    assert!(swap.contains("tests/swap_matrix.rs"));
    assert!(
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/swap_matrix.rs")).exists()
    );
}

/// The first screen shows that the input, the algorithm and the output format each swap,
/// and the Swap anything table lists exactly the choices the code has and the flags and
/// request keys that pick them.
#[test]
fn readme_shows_the_three_swappable_parts_and_only_real_choices() {
    use ontology_engine::pipeline::verifier::VerifierRegistry;

    let readme = read("README.md");
    let hero = readme.split("\n## ").next().unwrap();
    assert!(hero.contains("| 1 · Input | 2 · Algorithm | 3 · Output format |"));
    let strategies = StrategyRegistry::default().names();
    assert!(hero.contains(&format!("{} built in", strategies.len())));
    assert!(hero.contains("| `--strategy` | `-f` |"));
    assert!(hero.contains("[Swap](#swap-anything)"));

    let swap = section(&readme, "\n## Swap anything\n");
    let row = |part: &str| {
        swap.lines()
            .find(|l| l.starts_with(&format!("| **{part}** |")))
            .unwrap_or_else(|| panic!("Swap anything has no {part} row"))
            .to_string()
    };
    // Backticked names in the "What you can pick" column.
    let picks = |row: &str| -> Vec<String> {
        let cell = row.split('|').nth(2).unwrap();
        cell.split('`')
            .skip(1)
            .step_by(2)
            .map(String::from)
            .collect()
    };
    assert!(row("Input").contains("(#inputs)"));

    let algorithm = row("Algorithm");
    for name in picks(&algorithm) {
        assert!(strategies.contains(&name), "no built-in strategy {name}");
    }
    let mut formats = picks(&row("Output format"));
    let mut want: Vec<String> = every_output_format()
        .iter()
        .map(|f| f.as_str().to_string())
        .collect();
    formats.sort();
    want.sort();
    assert_eq!(formats, want, "Swap anything lists other output formats");

    for name in VerifierRegistry::default()
        .list()
        .into_iter()
        .map(|v| v.name)
    {
        assert!(swap.contains(&format!("`{name}`")), "misses {name}");
    }

    // The request keys the table names are the ones a request is read with.
    assert!(algorithm.contains("`\"extraction_strategy\"`"));
    assert!(row("Output format").contains("`\"output_format\"`"));
    let options: ExtractionOptions = serde_json::from_str(
        r#"{"extraction_strategy": "grounded_v2", "output_format": "turtle"}"#,
    )
    .unwrap();
    assert_eq!(options.extraction_strategy, "grounded_v2");
    assert_eq!(options.output_format.as_str(), "turtle");
}

#[test]
/// The intro explains what an ontology is for before naming any use case, and
/// lists the uses in the order people reach for an ontology: knowledge graph
/// first, then agent memory, then retrieval (RAG) built on top of it.
fn readme_intro_leads_with_what_an_ontology_is_for() {
    let readme = read("README.md");
    let intro = readme
        .lines()
        .find(|l| l.contains("**Ontology Anything** does the whole thing"))
        .expect("README intro paragraph");
    assert!(
        intro.starts_with("An ontology gives a domain one shared model"),
        "README intro should open with what an ontology is for, got: {intro}"
    );
    let pos = |w: &str| {
        intro
            .find(w)
            .unwrap_or_else(|| panic!("README intro misses {w}"))
    };
    let (kg, mem, rag) = (pos("knowledge graph"), pos("agent memory"), pos("RAG"));
    assert!(
        kg < mem && mem < rag,
        "README intro should name knowledge graph, then agent memory, then RAG"
    );
}

/// The schema robustness table of `docs/benchmarks.md` and the full table in
/// `docs/benchmark-results.md` quote `docs/schema-robustness.json`, the file
/// `ontology_bench --schema-robustness --check --write-results` writes.
#[test]
fn docs_quote_the_recorded_schema_robustness_results() {
    let report: serde_json::Value =
        serde_json::from_str(&read("docs/schema-robustness.json")).expect("valid JSON");
    let section = section(
        &read("docs/benchmarks.md"),
        "\n## Seven Ways to Write the Schema",
    );
    let section = section.as_str();
    let results = read("docs/benchmark-results.md");
    let full = results
        .split("## 0-schema.")
        .nth(1)
        .and_then(|s| s.split("\n## ").next())
        .expect("docs/benchmark-results.md has the 0-schema section");
    let f3 = |v: &serde_json::Value| format!("{:.3}", v.as_f64().unwrap());
    let mut rows = vec![report["reference"].clone()];
    rows.extend(report["variants"].as_array().unwrap().iter().cloned());
    assert!(
        rows.len() >= 7,
        "reference plus at least six schema variants"
    );
    for row in &rows {
        let id = row["id"].as_str().unwrap();
        let ent = f3(&row["entities"]["f1"]);
        let rel = f3(&row["relations"]["f1"]);
        let ufr = format!("{:.2}%", row["ufr"].as_f64().unwrap() * 100.0);
        let breaks = row["schema_violations"].to_string();
        let line = section
            .lines()
            .find(|l| {
                l.starts_with('|')
                    && if id == "tuned_reference" {
                        l.contains("*reference:*")
                    } else {
                        l.starts_with(&format!("| `{id}` |"))
                    }
            })
            .unwrap_or_else(|| {
                panic!("docs/benchmarks.md schema robustness table has no row for {id}")
            });
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(
            &cells[2..6],
            &[ent.as_str(), rel.as_str(), ufr.as_str(), breaks.as_str()],
            "docs/benchmarks.md row for {id} drifts from docs/schema-robustness.json"
        );
        let full_line = full
            .lines()
            .find(|l| l.starts_with(&format!("| `{id}` |")))
            .unwrap_or_else(|| {
                panic!("docs/benchmark-results.md 0-schema table has no row for {id}")
            });
        for want in [&ent, &rel] {
            assert!(
                full_line.contains(&format!("/ {want} |")),
                "docs/benchmark-results.md row for {id} lacks F1 {want}"
            );
        }
    }
    for (key, label) in [("entity_f1", "entity"), ("relation_f1", "relation")] {
        let s = &report[key];
        let spread = format!("{:.1}", s["spread"].as_f64().unwrap() * 100.0);
        let share = format!(
            "{:.1}%",
            s["worst_share_of_canonical"].as_f64().unwrap() * 100.0
        );
        for (doc, text) in [
            ("docs/benchmarks.md", section),
            ("docs/benchmark-results.md", full),
        ] {
            assert!(
                text.contains(&spread),
                "{doc} lacks the {label} F1 spread {spread}"
            );
            assert!(
                text.contains(&share),
                "{doc} lacks the {label} worst share {share}"
            );
        }
    }
}

/// The five-domain table of `docs/benchmarks.md` quotes `docs/domain-bench.json` (the run
/// `tests/domain_bench.rs` replays) and the frozen `datasets/domains/baseline.json`.
#[test]
fn readme_quotes_the_recorded_domain_results() {
    let now: serde_json::Value = serde_json::from_str(&read("docs/domain-bench.json")).unwrap();
    let before: serde_json::Value =
        serde_json::from_str(&read("datasets/domains/baseline.json")).unwrap();
    let section = section(
        &read("docs/benchmarks.md"),
        "\n## Your Schema, Five Domains",
    );
    let rows: Vec<Vec<String>> = section
        .lines()
        .filter(|l| l.starts_with("| ") && !l.starts_with("| Domain") && !l.starts_with("|---"))
        .map(|l| {
            l.trim_matches('|')
                .split('|')
                .map(|c| c.trim().trim_matches('*').to_string())
                .collect()
        })
        .collect();
    let f3 = |v: &serde_json::Value| format!("{:.3}", v.as_f64().unwrap());
    let pct = |v: &serde_json::Value| format!("{:.2}%", v.as_f64().unwrap() * 100.0);
    let domains = now["domains"].as_array().unwrap();
    assert_eq!(domains.len(), 5);
    for d in domains {
        let title = d["title"].as_str().unwrap();
        let row = rows.iter().find(|r| r[0] == title).unwrap_or_else(|| {
            panic!("docs/benchmarks.md five-domain table has no row for {title}")
        });
        let b = before["domains"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["id"] == d["id"])
            .unwrap();
        assert_eq!(row[1], d["docs"].to_string(), "{title} docs");
        assert_eq!(
            row[2],
            d["gold_relations"].to_string(),
            "{title} gold relations"
        );
        assert_eq!(row[3], f3(&d["entities"]["f1"]), "{title} entity F1");
        assert_eq!(
            row[4],
            f3(&b["relations"]["f1"]),
            "{title} baseline relation F1"
        );
        assert_eq!(row[5], f3(&d["relations"]["f1"]), "{title} relation F1");
        assert_eq!(row[6], pct(&d["ufr"]), "{title} unsupported facts");
    }
    let mean = rows.iter().find(|r| r[0] == "Mean").expect("mean row");
    assert_eq!(mean[3], f3(&now["mean_entity_f1"]));
    assert_eq!(mean[4], f3(&before["mean_relation_f1"]));
    assert_eq!(mean[5], f3(&now["mean_relation_f1"]));
    assert_eq!(
        mean[6],
        format!("{} (before {})", pct(&now["ufr"]), pct(&before["ufr"]))
    );
}

#[test]
fn docs_say_truncated_files_keep_their_complete_start() {
    let readme = read("docs/inputs.md");
    let skill = read("skills/ontology-anything/SKILL.md");
    let main = read("src/main.rs");
    assert!(main.contains("reject_damaged: bool"), "the CLI flag moved");
    for (name, doc) in [("docs/inputs.md", &readme), ("SKILL.md", &skill)] {
        assert!(
            doc.contains("read up to its last complete record"),
            "{name} does not say a truncated file keeps its complete start"
        );
        assert!(
            doc.contains("--reject-damaged"),
            "{name} misses --reject-damaged"
        );
        assert!(
            doc.contains("\"reject_damaged\": true"),
            "{name} misses the HTTP/gRPC option"
        );
    }
    assert!(
        ExtractionOptions::parse(r#"{"reject_damaged": true}"#)
            .unwrap()
            .reject_damaged
    );
}

/// The "Text tables" row of `docs/inputs.md` names every text table shape the reader knows, by
/// the name `meta.warnings` uses, so neither can change without the other.
#[test]
fn readme_lists_every_text_table_shape() {
    use ontology_engine::pipeline::grounded_v2::structured::text_tables::TextTableKind;
    let readme = read("docs/inputs.md");
    let row = readme
        .lines()
        .find(|l| l.starts_with("| Text tables |"))
        .expect("docs/inputs.md has a `Text tables` row");
    for k in TextTableKind::ALL {
        assert!(
            row.contains(k.label()),
            "docs/inputs.md Text tables row misses `{}`",
            k.label()
        );
    }
    let skill = read("skills/ontology-anything/SKILL.md");
    assert!(skill.contains("mysql>") && skill.contains("psql") && skill.contains("fixed-width"));
}

/// The server's model-free path is documented where service users read: the README's
/// "Run it as a service" section, `docs/api.md` and the agent skill all name the `offline`
/// provider and the opt-in that sends tables to the model.
#[test]
fn docs_describe_the_server_offline_provider_and_deterministic_first() {
    let service = section(&read("README.md"), "\n### Run it as a service");
    let api = section(&read("docs/api.md"), "\n## Run it as a service");
    let skill = read("skills/ontology-anything/SKILL.md");
    for (name, doc) in [
        ("README service section", service.as_str()),
        ("docs/api.md service section", api.as_str()),
        ("SKILL.md", skill.as_str()),
    ] {
        assert!(
            doc.contains(r#""provider": {"name": "offline"}"#),
            "{name} does not name the offline provider"
        );
        assert!(
            doc.contains("read_tables_with_model"),
            "{name} does not name read_tables_with_model"
        );
    }
    assert!(skill.contains("--read-tables-with-model"));
    // `offline` is a registered provider, so the example config may pick it.
    let mut example: ontology_engine::config::EngineConfig =
        toml::from_str(&read("config.example.toml")).unwrap();
    example.provider.default_provider = "offline".into();
    let engine = ontology_engine::api::OntologyEngine::new(example).unwrap();
    assert_eq!(engine.providers.read().unwrap().default_name(), "offline");
}
