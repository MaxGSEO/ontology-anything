//! Word 97-2003 `.doc`, Excel 97-2003 `.xls`, PowerPoint 97-2003 `.ppt` and Outlook
//! `.msg` files read into located segments. Two `.doc` files are real Word 97 output
//! (macOS `textutil`); the rest are built record by record in `fixtures`.
//! Test names start with `doc_`, `xls_`, `ppt_`, `msg_` or `damaged_`.

mod fixtures;

use fixtures::{DocOpts, MsgSpec, PptOpts, XlsBook};
use oa_convert::{convert, convert_as, sniff, Document, Error, Format, Locator, Role};

const ATLAS_EN: &[u8] = include_bytes!("fixtures/legacy/atlas-en.doc");
const TEAM_KO: &[u8] = include_bytes!("fixtures/legacy/team-ko.doc");

fn blocks(doc: &Document) -> Vec<(Role, String, String)> {
    doc.segments
        .iter()
        .map(|s| {
            (
                s.role,
                s.locator.describe(),
                s.as_text().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

fn para(n: u32) -> Locator {
    Locator {
        paragraph: Some(n),
        ..Locator::default()
    }
}

// ----------------------------------------------------------------------------- .doc

#[test]
fn doc_real_word97_file_reads_paragraphs_with_field_results_only() {
    assert_eq!(sniff(ATLAS_EN), Some(Format::Doc));
    let doc = convert(ATLAS_EN, None).unwrap();
    assert_eq!(doc.format, Format::Doc);
    let got: Vec<(Role, Locator, &str)> = doc
        .segments
        .iter()
        .map(|s| (s.role, s.locator.clone(), s.as_text().unwrap()))
        .collect();
    assert_eq!(
        got,
        vec![
            (Role::Body, para(1), "Project Atlas status report."),
            // The link is a HYPERLINK field: its code is dropped, its result kept.
            (
                Role::Body,
                para(2),
                "Alice Park leads Project Atlas at Core Platform Team."
            ),
            (Role::Body, para(3), "Budget review is due in March."),
        ]
    );
}

#[test]
fn doc_real_korean_table_rows_become_pipe_rows_for_the_table_parser() {
    let doc = convert(TEAM_KO, Some("doc")).unwrap();
    let b = blocks(&doc);
    assert_eq!(b.len(), 7, "{b:#?}");
    assert_eq!(
        b[0],
        (Role::Body, "paragraph 1".into(), "팀 구성 보고서".into())
    );
    assert_eq!(b[1].2, "아래 표는 프로젝트 담당자를 정리한 것이다.");
    let rows: Vec<&(Role, String, String)> = b.iter().filter(|x| x.0 == Role::Table).collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].1, "paragraph 3");
    assert_eq!(
        rows[0].2,
        "person | role | project | language | organization"
    );
    assert_eq!(
        rows[2].2,
        "솔나루 | Product Designer | Review Console | TypeScript | Developer Experience"
    );
    // An empty cell keeps its column: rows are closed by the paragraph properties.
    assert_eq!(
        rows[3].2,
        "Priya Natarajan | Staff Engineer | Evidence Verifier |  | Core Platform Team"
    );
    assert_eq!(b[6], (Role::Body, "paragraph 7".into(), "끝.".into()));
    // Every row has the header's five cells, as the table parser needs.
    for r in &rows {
        assert_eq!(r.2.split(" | ").count(), 5, "{}", r.2);
    }
}

#[test]
fn doc_compressed_and_utf16_pieces_fields_and_cell_marks() {
    let data = fixtures::doc(
        &[
            "\u{201c}Atlas\u{201d} kickoff \u{2013} notes",
            "알리스 박이 \x13 HYPERLINK \"https://x.io\" \x14Atlas 사이트\x15를 맡는다.",
            "Page \x13 PAGE \x151 of 2\tdone",
        ],
        &[
            &["name", "role"],
            &["Alice Park", "Lead"],
            &["Bob Lee", "Reviewer"],
        ],
        DocOpts {
            compressed: true,
            ..DocOpts::default()
        },
    );
    assert_eq!(sniff(&data), Some(Format::Doc));
    let doc = convert(&data, None).unwrap();
    let b = blocks(&doc);
    assert_eq!(
        b,
        vec![
            (
                Role::Body,
                "paragraph 1".into(),
                "\u{201c}Atlas\u{201d} kickoff \u{2013} notes".into()
            ),
            (
                Role::Body,
                "paragraph 2".into(),
                "알리스 박이 Atlas 사이트를 맡는다.".into()
            ),
            (Role::Body, "paragraph 3".into(), "Page 1 of 2\tdone".into()),
            (Role::Table, "paragraph 4".into(), "name | role".into()),
            (
                Role::Table,
                "paragraph 5".into(),
                "Alice Park | Lead".into()
            ),
            (
                Role::Table,
                "paragraph 6".into(),
                "Bob Lee | Reviewer".into()
            ),
        ]
    );
}

#[test]
fn doc_hints_name_the_format() {
    assert_eq!(Format::from_extension("DOC"), Some(Format::Doc));
    assert_eq!(Format::from_mime("application/msword"), Some(Format::Doc));
    assert_eq!(Format::Doc.mime(), "application/msword");
    let doc = convert_as(ATLAS_EN, Format::Doc).unwrap();
    assert_eq!(doc.segments.len(), 3);
}

// ----------------------------------------------------------------------------- .xls

fn team_book() -> XlsBook {
    use fixtures::{xls_boolerr, xls_formula, xls_labelsst, xls_mulrk, xls_number, xls_rk};
    let mut cells = Vec::new();
    // Header row from the shared strings.
    for (c, i) in [0u32, 1, 2, 3, 4].iter().enumerate() {
        cells.extend(xls_labelsst(0, c as u16, 0, *i));
    }
    // Alice: RK integer id, date via built-in format 14, zero padded code, TRUE.
    cells.extend(xls_labelsst(1, 0, 0, 5));
    cells.extend(xls_rk(1, 1, 0, (1042 << 2) | 2));
    cells.extend(xls_number(1, 2, 1, 46_006.0)); // 2025-12-15
    cells.extend(xls_number(1, 3, 3, 123.0));
    cells.extend(xls_boolerr(1, 4, 1, false));
    // Bob: MULRK (id, date in a custom format, code), then #DIV/0!.
    cells.extend(xls_labelsst(2, 0, 0, 6));
    cells.extend(xls_mulrk(
        2,
        1,
        &[
            (0, (1043 << 2) | 2),
            (2, (46_007 << 2) | 2),
            (3, (7 << 2) | 2),
        ],
    ));
    cells.extend(xls_boolerr(2, 4, 0x07, true));
    // Formulas: a cached number with a fraction and a cached string.
    cells.extend(xls_labelsst(3, 0, 0, 7));
    cells.extend(xls_formula(3, 1, 0, 12.5, None));
    cells.extend(xls_formula(3, 2, 0, 0.0, Some("pending, \"soon\"")));
    let notes = fixtures::xls_label(0, 0, "Atlas ships in Q3", None);
    XlsBook {
        codepage: Some(1200),
        sst: [
            "name",
            "id",
            "joined",
            "code",
            "active",
            "Alice Park",
            "Bob Lee",
            "Total",
        ]
        .map(String::from)
        .to_vec(),
        sst_limit: 8224,
        formats: vec![(164, "yyyy\\-mm\\-dd;@".into()), (165, "00000".into())],
        xf_fmts: vec![0, 14, 164, 165],
        sheets: vec![
            ("Team".into(), None, cells),
            // A chart sheet: its number must not show up as a cell.
            ("Chart1".into(), None, xls_number(0, 0, 0, 99.0)),
            ("Notes".into(), None, notes),
        ],
        chart_sheets: vec![1],
        ..XlsBook::default()
    }
}

#[test]
fn xls_sheets_become_csv_tables_with_sheet_and_cell_range() {
    let data = fixtures::xls_book(&team_book());
    assert_eq!(sniff(&data), Some(Format::Xls));
    let doc = convert(&data, None).unwrap();
    assert_eq!(doc.format, Format::Xls);
    let b = blocks(&doc);
    assert_eq!(b.len(), 2, "{b:#?}");
    assert_eq!(b[0].0, Role::Table);
    assert_eq!(b[0].1, "Team!A1:E4");
    assert_eq!(
        b[0].2,
        "name,id,joined,code,active\n\
         Alice Park,1042,2025-12-15,00123,TRUE\n\
         Bob Lee,1043,2025-12-16,00007,#DIV/0!\n\
         Total,12.5,\"pending, \"\"soon\"\"\",,"
    );
    assert_eq!(doc.segments[0].locator.sheet.as_deref(), Some("Team"));
    assert_eq!(doc.segments[0].locator.cell_range.as_deref(), Some("A1:E4"));
    // The chart sheet between them is skipped.
    assert_eq!(b[1].1, "Notes!A1:A1");
    assert_eq!(b[1].2, "Atlas ships in Q3");
}

#[test]
fn xls_shared_strings_split_across_continue_records() {
    let long = "Alice Park leads Project Atlas and reviews every release note".to_string();
    let korean = "솔나루는 리뷰 콘솔을 설계하고 개발자 경험 팀에서 일한다".to_string();
    let book = XlsBook {
        codepage: Some(1200),
        // 20-byte payloads: both strings break mid-text, the Korean one several times.
        sst: vec!["short".into(), long.clone(), korean.clone(), "tail".into()],
        sst_limit: 20,
        xf_fmts: vec![0],
        sheets: vec![(
            "S".into(),
            None,
            (0..4u32)
                .flat_map(|i| fixtures::xls_labelsst(i as u16, 0, 0, i))
                .collect(),
        )],
        ..XlsBook::default()
    };
    let doc = convert(&fixtures::xls_book(&book), None).unwrap();
    assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
    let text = doc.segments[0].as_text().unwrap();
    assert_eq!(text, format!("short\n{long}\n{korean}\ntail"));
}

#[test]
fn xls_date1904_workbooks_shift_dates() {
    let book = XlsBook {
        date1904: true,
        xf_fmts: vec![0, 14],
        sheets: vec![("D".into(), None, fixtures::xls_number(0, 0, 1, 44_544.0))],
        ..XlsBook::default()
    };
    let doc = convert(&fixtures::xls_book(&book), None).unwrap();
    // 1904 system: serial 44544 is 2025-12-15, 1462 days later than in the 1900 system.
    assert_eq!(doc.segments[0].as_text(), Some("2025-12-15"));
}

#[test]
fn xls_biff5_byte_strings_decode_with_the_code_page_cp949() {
    let sheet_name = [0xBD, 0xC3, 0xC6, 0xAE]; // 시트
    let mut cells = fixtures::xls_label(0, 0, "", Some(&[0xC7, 0xD1, 0xB1, 0xDB])); // 한글
    cells.extend(fixtures::xls_label(
        0,
        1,
        "",
        Some(&[0xBC, 0xD6, 0xB3, 0xAA, 0xB7, 0xE7]), // 솔나루
    ));
    cells.extend(fixtures::xls_number(1, 0, 0, 3.0));
    let book = XlsBook {
        biff5: true,
        codepage: Some(949),
        xf_fmts: vec![0],
        sheets: vec![("x".into(), Some(sheet_name.to_vec()), cells)],
        ..XlsBook::default()
    };
    let data = fixtures::xls_book(&book);
    assert_eq!(sniff(&data), Some(Format::Xls));
    let doc = convert(&data, None).unwrap();
    assert_eq!(doc.segments[0].locator.sheet.as_deref(), Some("시트"));
    assert_eq!(doc.segments[0].locator.cell_range.as_deref(), Some("A1:B2"));
    assert_eq!(doc.segments[0].as_text(), Some("한글,솔나루\n3,"));
}

#[test]
fn xls_hints_and_plain_builder() {
    assert_eq!(Format::from_extension("xls"), Some(Format::Xls));
    assert_eq!(
        Format::from_mime("application/vnd.ms-excel"),
        Some(Format::Xls)
    );
    let data = fixtures::xls(&[("Team", &[&["name", "project"], &["Alice Park", "Atlas"]])]);
    let doc = convert(&data, Some("application/vnd.ms-excel")).unwrap();
    assert_eq!(
        doc.segments[0].as_text(),
        Some("name,project\nAlice Park,Atlas")
    );
}

// ----------------------------------------------------------------------------- .ppt

#[test]
fn ppt_slides_and_notes_follow_the_presentation_order() {
    let data = fixtures::ppt(
        &[
            (
                &["Q3 Review", "Alice Park leads Project Atlas.\nBudget: 1.2M"],
                None,
                Some("Thank the Atlas team."),
            ),
            (&["Roadmap"], Some("Draft – not final"), None),
            (&["아틀라스 일정"], None, Some("솔나루가 발표한다.")),
        ],
        PptOpts::default(),
    );
    assert_eq!(sniff(&data), Some(Format::Ppt));
    let doc = convert(&data, None).unwrap();
    assert_eq!(doc.format, Format::Ppt);
    let b = blocks(&doc);
    assert_eq!(
        b,
        vec![
            (
                Role::Body,
                "slide 1".into(),
                "Q3 Review\nAlice Park leads Project Atlas.\nBudget: 1.2M".into()
            ),
            (
                Role::Notes,
                "slide 1, notes".into(),
                "Thank the Atlas team.".into()
            ),
            (
                Role::Body,
                "slide 2".into(),
                "Roadmap\nDraft – not final".into()
            ),
            (Role::Body, "slide 3".into(), "아틀라스 일정".into()),
            (
                Role::Notes,
                "slide 3, notes".into(),
                "솔나루가 발표한다.".into()
            ),
        ]
    );
    // Same locator shape as PPTX notes.
    let notes = &doc.segments[1].locator;
    assert_eq!(notes.slide, Some(1));
    assert_eq!(notes.section.as_deref(), Some("notes"));
}

#[test]
fn ppt_byte_atoms_and_a_missing_current_user_stream() {
    let data = fixtures::ppt(
        &[
            (&["Café menu"], None, Some("Ask Zoë.")),
            (&["Second"], None, None),
        ],
        PptOpts {
            bytes_atoms: true,
            no_current_user: true,
            ..PptOpts::default()
        },
    );
    let doc = convert(&data, Some("ppt")).unwrap();
    let b = blocks(&doc);
    assert_eq!(b[0], (Role::Body, "slide 1".into(), "Café menu".into()));
    assert_eq!(
        b[1],
        (Role::Notes, "slide 1, notes".into(), "Ask Zoë.".into())
    );
    assert_eq!(b[2], (Role::Body, "slide 2".into(), "Second".into()));
}

#[test]
fn ppt_hints_name_the_format() {
    assert_eq!(Format::from_extension("ppt"), Some(Format::Ppt));
    assert_eq!(
        Format::from_mime("application/vnd.ms-powerpoint"),
        Some(Format::Ppt)
    );
}

// ----------------------------------------------------------------------------- .msg

#[test]
fn msg_headers_recipients_body_and_attachments() {
    let data = fixtures::msg(&MsgSpec {
        subject: Some("아틀라스 Q3 검토"),
        from: Some(("Alice Park", "alice@atlas.example")),
        recipients: &[
            ("Bob Lee", "bob@atlas.example", 1),
            ("솔나루", "naru@atlas.example", 1),
            ("Priya Natarajan", "priya@atlas.example", 2),
            ("Hidden", "bcc@atlas.example", 3),
        ],
        body: Some("Hi Bob,\r\nAlice Park leads Project Atlas.\r\n"),
        html: Some("<p>ignored when a plain body exists</p>"),
        attachments: &["budget.xlsx", "회의록.pdf"],
        sent_unix: Some(1_797_413_400),
        ..MsgSpec::default()
    });
    assert_eq!(sniff(&data), Some(Format::Msg));
    let doc = convert(&data, None).unwrap();
    assert_eq!(doc.format, Format::Msg);
    assert_eq!(doc.title.as_deref(), Some("아틀라스 Q3 검토"));
    let b = blocks(&doc);
    assert_eq!(
        b,
        vec![
            (
                Role::Headers,
                "headers".into(),
                "From: Alice Park <alice@atlas.example>\n\
                 To: Bob Lee <bob@atlas.example>, 솔나루 <naru@atlas.example>\n\
                 Cc: Priya Natarajan <priya@atlas.example>\n\
                 Date: 2026-12-16T09:30:00Z\n\
                 Subject: 아틀라스 Q3 검토"
                    .into()
            ),
            (
                Role::Body,
                "body".into(),
                "Hi Bob,\nAlice Park leads Project Atlas.".into()
            ),
            (
                Role::Attachments,
                "attachments".into(),
                "Attachments: budget.xlsx, 회의록.pdf".into()
            ),
        ]
    );
    // Same segment shape as the .eml reader.
    let eml = convert(fixtures::eml().as_bytes(), None).unwrap();
    let roles = |d: &Document| d.segments.iter().map(|s| s.role).collect::<Vec<_>>();
    assert_eq!(roles(&eml), roles(&doc));
}

#[test]
fn msg_code_page_strings_and_html_body_fallback() {
    let data = fixtures::msg(&MsgSpec {
        from: Some(("Bob Lee", "/O=ATLAS/OU=EXCHANGE/CN=BOB")),
        recipients: &[("Alice Park", "alice@atlas.example", 1)],
        html: Some(
            "<html><body><p>Budget approved.</p><p>Alice Park signs Friday.</p></body></html>",
        ),
        string8: true,
        codepage: Some(949),
        extra: vec![(
            "__substg1.0_0037001E".into(),
            vec![0xC6, 0xC0, 0x20, 0xBA, 0xB8, 0xB0, 0xED, 0xBC, 0xAD, 0],
        )],
        ..MsgSpec::default()
    });
    let doc = convert(&data, Some("msg")).unwrap();
    assert_eq!(doc.title.as_deref(), Some("팀 보고서"));
    let b = blocks(&doc);
    assert_eq!(
        b[0].2,
        "From: Bob Lee\nTo: Alice Park <alice@atlas.example>\nSubject: 팀 보고서"
    );
    assert_eq!(
        b[1],
        (
            Role::Body,
            "body".into(),
            "Budget approved.\nAlice Park signs Friday.".into()
        )
    );
    assert_eq!(b.len(), 2);
}

#[test]
fn msg_hints_name_the_format() {
    assert_eq!(Format::from_extension("msg"), Some(Format::Msg));
    assert_eq!(
        Format::from_mime("application/vnd.ms-outlook"),
        Some(Format::Msg)
    );
}

// ----------------------------------------------------------------------------- damaged

fn is_protected(r: Result<Document, Error>, want: &str) {
    match r {
        Err(Error::Protected { format, .. }) => assert_eq!(format, want),
        other => panic!("{want}: expected Protected, got {other:?}"),
    }
}

#[test]
fn damaged_encrypted_doc_xls_and_ppt_are_protected() {
    let doc = fixtures::doc(
        &["secret"],
        &[],
        DocOpts {
            encrypted: true,
            ..DocOpts::default()
        },
    );
    is_protected(convert(&doc, None), "doc");
    let mut book = team_book();
    book.filepass = true;
    is_protected(convert(&fixtures::xls_book(&book), None), "xls");
    let ppt = fixtures::ppt(
        &[(&["secret"], None, None)],
        PptOpts {
            encrypted: true,
            ..PptOpts::default()
        },
    );
    is_protected(convert(&ppt, None), "ppt");
    // The error says what happened in words.
    let msg = convert(&doc, None).unwrap_err().to_string();
    assert!(msg.contains("doc") && msg.contains("password"), "{msg}");
}

#[test]
fn damaged_streams_that_lie_about_their_length_are_malformed() {
    // A workbook stream whose last record runs past its end.
    let mut stream = fixtures::biff(0x0809, &[0, 6, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    stream.extend_from_slice(&0x00FCu16.to_le_bytes());
    stream.extend_from_slice(&500u16.to_le_bytes());
    stream.extend_from_slice(&[1, 0, 0, 0]);
    let data = fixtures::cfb(&[("Workbook", stream)]);
    assert!(
        matches!(
            convert(&data, None),
            Err(Error::Malformed { format: "xls", .. })
        ),
        "{:?}",
        convert(&data, None)
    );
    // A Word piece that points past the end of WordDocument.
    let mut data = fixtures::doc(&["Alice Park leads Atlas."], &[], DocOpts::default());
    let pos = data
        .windows(4)
        .position(|w| w == [0x02, 0x10, 0, 0])
        .expect("CLX in the table stream");
    // One piece: lcb 16 = 2 CPs + one 8-byte Pcd; its fc follows 2 bytes of flags.
    let fc_at = pos + 1 + 4 + 8 + 2;
    data[fc_at..fc_at + 4].copy_from_slice(&0x0010_0000u32.to_le_bytes());
    assert!(
        matches!(
            convert(&data, None),
            Err(Error::Malformed { format: "doc", .. })
        ),
        "{:?}",
        convert(&data, None)
    );
    // A compound file whose header is cut short is malformed, not "unsupported".
    let r = convert(&ATLAS_EN[..300], None);
    assert!(matches!(r, Err(Error::Malformed { .. })), "{r:?}");
}

fn samples() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("doc", ATLAS_EN.to_vec()),
        ("doc", TEAM_KO.to_vec()),
        (
            "doc",
            fixtures::doc(
                &["\u{201c}Atlas\u{201d}", "한글 \x13 PAGE \x141\x15"],
                &[&["a", "b"], &["c", "d"]],
                DocOpts {
                    compressed: true,
                    ..DocOpts::default()
                },
            ),
        ),
        ("xls", fixtures::xls_book(&team_book())),
        (
            "ppt",
            fixtures::ppt(
                &[
                    (&["One", "Alice"], Some("box"), Some("notes")),
                    (&["Two"], None, None),
                ],
                PptOpts::default(),
            ),
        ),
        (
            "msg",
            fixtures::msg(&MsgSpec {
                subject: Some("Atlas"),
                from: Some(("Alice", "a@x.io")),
                recipients: &[("Bob", "b@x.io", 1), ("Cy", "c@x.io", 2)],
                body: Some("Hi"),
                attachments: &["a.pdf"],
                sent_unix: Some(1_797_413_400),
                ..MsgSpec::default()
            }),
        ),
    ]
}

/// Cuts every sample at many lengths and reads each cut twice (sniffed and as the
/// hinted format): nothing may panic, a cut that fails says Malformed, and a cut that
/// still reads (it only lost unused padding) gives exactly the whole file's segments.
#[test]
fn damaged_truncated_files_never_panic_and_fail_as_malformed() {
    let mut calls = 0usize;
    let mut malformed = 0usize;
    for (ext, data) in samples() {
        let format = Format::from_extension(ext).unwrap();
        let whole = convert(&data, None)
            .unwrap_or_else(|e| panic!("{ext} sample must read whole: {e}"))
            .segments;
        let step = (data.len() / 300).max(1);
        let cuts = (0..data.len()).step_by(step).chain([1, 7, 511, 512, 513]);
        for cut in cuts.filter(|&c| c < data.len()) {
            let part = &data[..cut];
            let results =
                std::panic::catch_unwind(|| (convert(part, Some(ext)), convert_as(part, format)))
                    .unwrap_or_else(|_| panic!("{ext} cut at {cut} panicked"));
            for r in [results.0, results.1] {
                calls += 1;
                match r {
                    Ok(d) => assert_eq!(d.segments, whole, "{ext} cut at {cut} lost text"),
                    Err(Error::Malformed { .. }) => malformed += 1,
                    Err(e) => panic!("{ext} cut at {cut}: expected Malformed, got {e:?}"),
                }
            }
        }
    }
    assert!(calls > 3000, "only {calls} calls");
    assert!(
        malformed * 10 > calls * 8,
        "{malformed} of {calls} cuts were malformed"
    );
}

/// Overwrites bytes at pseudo-random places (fixed seed) inside each stream area:
/// every read ends in a result or an error, never a panic or a hang.
#[test]
fn damaged_random_bytes_never_panic() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (ext, data) in samples() {
        let format = Format::from_extension(ext).unwrap();
        for round in 0..150 {
            let mut d = data.clone();
            for _ in 0..1 + round % 8 {
                let at = 512 + (next() as usize) % (d.len() - 512);
                d[at] = next() as u8;
            }
            let r = std::panic::catch_unwind(|| convert_as(&d, format));
            assert!(r.is_ok(), "{ext} round {round} panicked");
        }
    }
}
