# Inputs

[← README](../README.md)

Every file is detected by its magic bytes and routed to a Rust-native preprocessor; the extension only breaks ties.

## Formats

| Kind | Formats | Each fact points to |
|---|---|---|
| Text | TXT, Markdown, CSV, TSV, JSON, JSONL, YAML, XML, HTML, XHTML, TOML, in UTF-8, UTF-16 or a legacy encoding. CP949, EUC-JP, Shift_JIS, GBK, Big5, KOI8-R/U, Windows-874 (TIS-620) and Windows-1250 to 1258 (ISO-8859-1 included) are told apart by how the text reads; an HTML `<meta charset>` or XML `encoding` wins over the guess, `--encoding windows-1251` forces one, and `meta.source_encoding` names the one used. Tables and records parse deterministically with zero model calls; without a schema, one is induced from the columns. | Character offsets, or line |
| RDF data | Turtle, TriG, N-Triples, N-Quads, JSON-LD, RDF/XML (`.ttl`, `.trig`, `.nt`, `.nq`, `.jsonld`, `.rdf`, `.owl`; also known by content) | Line (Turtle, TriG, N-Triples, N-Quads), JSON Pointer of the node object (JSON-LD) or element path (RDF/XML), and the named graph as `section`. Triples become entities, typed properties and relations (`foaf:knows` → `KNOWS`) with zero model calls; classes in the same file become the schema, and this engine's own Turtle and JSON-LD output reads back to the same graph. |
| Documents | PDF | Page, in reading order across columns; table rows as `cell \| cell`. Charts, diagrams and photos on a text page go to the vision model with their page, picture number and box (`image`, `image_bbox`); icons, thin rules and a logo repeated on every page are skipped. A scanned page goes through the image path. |
| | DOCX | Paragraph and the heading above it. Multi-row tables go through the table parser with zero model calls. |
| | DOC (Word 97-2003) | Paragraph. Table rows come out as `cell \| cell`, including empty cells, and go through the table parser with zero model calls. A link or other field keeps only its visible text. |
| | PPTX | Slide, slide tables, or speaker notes |
| | PPT (PowerPoint 97-2003) | Slide (placeholders and text boxes) or speaker notes |
| | XLSX, ODS | Sheet and cell range. Rust parses each sheet as a CSV table, decodes Excel serial dates to ISO 8601, and keeps the leading zeros of a number format that is only zeros (`00000` shows 123 as `00123`). |
| | XLS (Excel 97-2003 and 5/95) | Sheet and cell range, the same as XLSX: one CSV table per sheet, dates in ISO 8601, cached formula results, and text in the workbook's code page (CP949 included) |
| | HWP, HWPX | Paragraph and the outline heading above it. Multi-row tables go through the table parser with zero model calls. |
| | EPUB | Chapter |
| | EML | The `From`, `To` and `Cc` header line of each person, body (UTF-8, EUC-KR/CP949, Shift_JIS, GBK, Latin-1), and each attachment as a file of its own (`deal.eml/orders.csv`, then that file's lines or cells). People, the message, replies and attachments come with zero model calls, so `--offline` works without a schema. |
| | MSG (Outlook) | Same as EML: header block (sender, To and Cc recipients, sent time, subject), body (plain text, else HTML as text), and each attachment's bytes read as a file of its own; an embedded message is read as a forwarded mail |
| | MBOX | File, header line and timestamp. Email threads (`In-Reply-To`), senders, recipients, CC and attachments (read as files of their own, like EML) with zero model calls. |
| | ODT, ODP, RTF | Paragraph, slide, speaker notes and the heading above them. Tables go through the table parser. |
| Merged cells, two-row headers | HTML `rowspan`/`colspan`, DOCX `gridSpan`/`vMerge`, XLSX `mergeCells`, XLS `MERGEDCELLS`, ODS and ODT spanned cells; CSV, sheets and document tables whose header is written over two or three rows, or whose first column names a group once and leaves the rows below it blank | The cell where the value is written: a merged cell repeats in every row and column it covers, and each copy cites the merged cell itself (`A2`, its line or paragraph). `지역 \| 2023 \| \| 2024` over `\| 매출 \| 이익 \| 매출 \| 이익` gives the columns `2023 매출` … `2024 이익`, and the sub-header row is no record. Two tables next to each other stay two tables. With zero model calls; `meta.warnings` counts the cells expanded, the header rows merged and the blank cells filled. |
| Tables in documents | HTML, DOCX, DOC, PDF, PPTX, HWP, HWPX, ODT, RTF, EPUB, Markdown | The document's own place: page, paragraph, slide or chapter, else character offsets and line. With `--offline` and no schema, each table next to headings and paragraphs is carved out and read like a CSV file: named after the heading or `<caption>` above it or its section heading, with typed columns, and foreign keys between tables of the same document as relations. The prose is skipped, and `meta.warnings` gives how many characters were not read. |
| Text tables | ASCII box/MySQL (`+---+` borders, `mysql>` sessions), psql (`---+---`), Org (`\|---+---\|`), GFM without outer pipes (`a \| b` over `---\|---`), reST simple (`===  ===`), reST grid (`+===+`) and fixed-width columns aligned with spaces, in TXT, Markdown, `.rst`, `.org`, files without an extension, e-mail bodies and text converted from PDF, DOCX and other documents | Line and character offsets of each cell as written, never of a cleaned-up copy. They read like a Markdown pipe table with zero model calls, with or without `--schema`: borders, `mysql>` and `postgres=#` prompts and `N rows in set` / `(N rows)` footers are no records, and `meta.warnings` names the shapes read, how many, and the lines skipped. A fixed-width table needs a header of column names over two rows or more that split at the same blank columns; aligned paragraphs, indented code, logs, number grids and CSV are not read as tables. |
| Archives | ZIP, TAR, TAR.GZ / TGZ (nested up to 3 levels) | Path of the file inside the archive, then that file's own locator. At most 10,000 entries and 512 MB unpacked; entries compressed more than 250:1, `../` paths and absolute paths are skipped. |
| Compressed files | `.gz`, `.zst`, `.bz2`, `.xz` holding one file (`orders.csv.gz`, `events.jsonl.zst`, `dump.json.bz2`, `sitemap.xml.xz`) | The inner file's own locator: lines and offsets count in the decompressed text, so they match the plain file. Read as the name without the compression extension (else the gzip header's name, else its bytes); the same size, 250:1 ratio and 3-level limits as archives. |
| Files cut short | XLSX, DOCX, PPTX, ODF, HWPX, EPUB and ZIP without their central directory; `.gz`, `.zst`, `.bz2`, `.xz` without their end | The same locators as the whole file. A truncated file is read up to its last complete record (row, line, element) and `meta.warnings` says where it ends and which entries were dropped; the half record is never read. `--reject-damaged` (HTTP/gRPC `"reject_damaged": true`) refuses such files instead. |
| Databases & SQL | SQLite 3 (`.sqlite`, `.sqlite3`, `.db`), SQL scripts and dumps (`.sql`: pg_dump, mysqldump, `sqlite3 .dump`) | Table (`sheet`) and row or line. Pure-Rust B-tree reader extracts tables, rows, views and declared foreign-key relations with zero model calls. Dumps keep their data: `INSERT`, `REPLACE` and pg_dump `COPY ... FROM stdin` rows become the same row entities, linked by foreign keys declared inline or added later by `ALTER TABLE`, each citing the line its row starts on; statements it cannot read, binary values and keys that match no row are counted in `meta.warnings`. A partitioned table is one table, as auto-ontology-mcp `b4600930` (AOM-243) catalogues it: `PARTITION OF`, pg_dump's `ATTACH PARTITION` and nested partitions fold into the top table, so rows inserted or copied into `events_2024` are `Event` entities with the parent's foreign keys (`partition` names where they were written), and the `PARTITION BY` key becomes the type's `partition_key`. |
| Source code | Python, JavaScript, TypeScript, Rust, Go, Java, C, C++, C#, Kotlin, Swift | File and line. Modules, classes, functions, `EXTENDS`, `CALLS` and `IMPORTS` come from a built-in parser with zero model calls. |
| Chat exports | Slack (export JSON), Discord (DiscordChatExporter JSON), Telegram (Desktop JSON), KakaoTalk (PC, mobile and macOS CSV, Korean and English), WhatsApp (Android, iOS and ISO dates) | File, line, message time and thread. Speakers, messages, replies and threads with zero model calls. |
| Subtitles & transcripts | SRT, WebVTT (`.vtt`, Teams `<v Name>` voices), YouTube SBV, from Zoom, Teams, Google Meet, YouTube and Whisper | File, cue line and time span (`start_ms`, `end_ms`; `_locator` reads `00:00:05-00:00:08`). Speakers, utterances, `SPOKE`, `PART_OF` and `NEXT` with zero model calls; with `--offline --schema`, facts in the spoken text keep their cue's time. |
| Logs | Apache and nginx access logs (Common, Combined), syslog (RFC 3164, RFC 5424, ISO-timestamped rsyslog), logfmt (`key=value`), as `.log`, `.txt`, rotated `access.log.1`, no extension, `.log.gz` or inside a ZIP; known by content when 80% of the first 20 lines follow one grammar | File, line and the log's own `timestamp` (`_locator` reads `access.log, line 2, 2026-10-10T13:56:01+09:00`). Requests, clients, users, endpoints and user agents (`SENT`, `REQUESTED`, `MADE_BY`), or log entries, processes and hosts (`LOGGED_BY`, `RUNS_ON`) with zero model calls; logfmt rows go through the table schema induction. An RFC 3164 time has no year, so it stays as written; tokens, keys, passwords and `Bearer` credentials become `REDACTED`, and `meta.warnings` counts both, plus any line that fit no grammar. |
| Obsidian notes | Markdown (`.md`, `.markdown`) with YAML frontmatter or `[[wikilinks]]`, a folder or ZIP of notes, or any Markdown file under `--vault-root` | File, line and the heading above it (`section`). Each note is a `Note` (frontmatter `aliases` as aliases, frontmatter and body `#tags` as `tags`). `[[Note]]`, `[[Note\|alias]]`, `[[Note#Heading]]`, `![[Embed]]` and `[text](Note.md)` become `LINKS_TO`, with the link's `#Heading` as `heading`, and each heading section becomes a passage (`line N`, `lines A-B`), all with zero model calls. Links resolve the way Obsidian resolves them (name without extension, shortest path) across a folder, ZIP or vault. Links inside code, the `.obsidian/` and `.trash/` folders and links to missing notes are skipped, and `meta.warnings` counts the missing ones. |
| Calendars, contacts | ICS (`VEVENT`, `VTODO`), vCard (including Quoted-Printable) | File and line. Events, tasks, organizers, attendees, places, people, organizations and titles with zero model calls. |
| Feeds & citations | RSS 2.0, Atom, BibTeX (`.bib`) | File, line and timestamp. Feeds, articles, publications, authors, venues, publishers and topics with zero model calls. |
| Notebooks | Jupyter `.ipynb` | Cell and line. Code cells go through the code parser, Markdown cells through the model. |
| Maps | GeoJSON, GPX, KML | Feature pointer, or file and line. Features, placemarks, waypoints, tracks, routes and point-in-polygon `LOCATED_IN` with zero model calls. |
| Columnar data | Parquet, Avro object container files (null, deflate, snappy, zstandard codecs), Arrow IPC files (`.arrow`, Feather v2 `.feather`, `.ipc`) and streams (`.arrows`); known by their magic bytes, inside a ZIP or a `.gz` too | Row as `line` and, for nested values, a JSON Pointer (`/0/items/0/sku`). Struct, list and map columns read like the same records written as JSON: `HAS_` children, repeated values as entities, references. A flat file reads like a CSV file (line 1 is its header) with foreign keys between files. Every row is read, row group by row group, block by block, batch by batch, with zero model calls; decimals keep their scale, dates and timestamps are ISO 8601 with their offset. A file cut short keeps its complete row groups, blocks or batches and `meta.warnings` names the byte or block where it ends; Feather v1 is refused with the reason. |
| Images | PNG, JPEG, WebP, GIF, BMP, TIFF | OCR line box. A file named as a diagram (`architecture.png`, `org-chart.jpg`, `조직도.png`) is read with its arrows and lines as relations. EXIF and PNG text tags (`exif:IFD0/Model`, `exif:GPS/GPSLatitude`): a `Photo` with its capture time, `Device`, `Place` and `Person`, with zero model calls. |
| Audio | WAV, MP3, M4A, OGG, Opus, FLAC | Timestamps. ID3, Vorbis comments, MP4 and RIFF tags (`id3:TPE1`, `vorbis:ALBUM`): a `Recording` with its `Person`, `Album` and `Genre`, with zero model calls. |
| Video | MP4, MOV, WebM, MKV, OGV | Keyframe and timestamps. `mvhd`, `ilst` and QuickTime tags (`mp4:moov/mvhd/creation_time`, `mp4:moov/udta/©xyz`): a `Video` with its capture time, length, `Device` and `Place`, with zero model calls. |

Each provenance records where the fact came from (`page`, `image`, `image_bbox`, `slide`, `sheet`, `cell_range`, `paragraph`, `chapter`, `section`, `file`, `line`, `cell`, `timestamp`, `thread`, `pointer`, `start_ms`, `end_ms`), and every output format includes it, down to `_locator` for auto-ontology-mcp. The [`oa-convert`](../crates/oa-convert) crate reads the documents. It is pure Rust and needs no system libraries. With `--offline` there is no vision model, so pictures inside a document are skipped, the text is still read, and `meta.warnings` says how many were skipped. A photo, recording or video on its own still gives what its tags say offline, each fact citing its tag as `pointer`; a file with no tags gives an empty result and a warning. A photo's GPS tag can give away a home address: `--no-location` (HTTP and gRPC `options.no_location`) leaves every position, `Place` and `CAPTURED_AT` out of every format, and when positions are kept `meta.warnings` says how many files carried one.

## Tables and records without a model

You can try it without an API key. From a clone, run it offline and Rust parses CSV, TSV, JSON, JSONL, YAML, TOML, XML, and HTML or Markdown tables and spreadsheets with zero model calls, and nested documents too: API responses, `docker-compose.yml`, config TOML, XML exports. Without `--schema`, the schema comes from the columns or the tree: `organization` values become `Organization` entities, `orders.customer_id` links to `customers.csv`, `parent_id`, `manager_id` or `reports_to` links rows of its own table (a 6-row `categories.csv` with 4 parents gives 4 `Category` → `Category` `HAS_PARENT` relations), `employees` inside a department become `Employee` entities linked by `HAS_EMPLOYEE`, and `manager: "Alice"` becomes a `MANAGER` relation. A cell that lists several values becomes one entity per value, as a JSON array does: `authors` holding `Alice Kim, Bob Lee` (or `;`, `|`, a line break inside a spreadsheet cell) gives two `Author` entities linked by `HAS_AUTHOR`, each citing its own name in the cell, while `Kim, Alice`, `1,200` and `Seoul, Korea` stay one value. A `Weight (g)` column becomes `weight_g` with `unit: g`, and a column that writes `1.5 t` and `300 kg` is read in tonnes. Headings and paragraphs around a table are skipped with a warning. Tables inside HTML, DOCX, PDF, PPTX, HWP, ODT, RTF and EPUB documents read the same way without `--schema`, each citing its page, paragraph or slide. A file declared as CSV or TSV keeps a short row and a long row, skips a title line and a `sep=` line, and gives a blank or repeated header its own name. JSON and JSONL as real pipelines write them read too: a broken or cut-off JSONL line is skipped, `NaN` and `Infinity` become null, `//` and `/* */` comments are ignored, a number past `f64` such as `1e400` stays as written, a document cut off before its closing bracket keeps the records finished before the cut, a repeated key keeps its last value, and a `.json` or `.jsonl` file that reads nowhere fails with the line and column of its first error. `meta.warnings` counts each of those repairs and does not quote a cell:

```bash
ontology-anything extract examples/team.csv --offline                                 # schema induced from the columns
ontology-anything extract examples/team.csv --schema examples/team.schema.yaml --offline  # or your own types
ontology-anything extract ~/Pictures/trip/ --offline --merge --no-location             # who shot what, when, with which camera
```

## Prose and media

Prose, images, audio, and video go through a model: one on your own machine, or any model on OpenRouter. Offline, photos, audio and video give only what their embedded tags say. Video also needs **`ffmpeg`** on your `PATH`.

```bash
ontology-anything extract notes.md --base-url http://localhost:11434/v1 --model llama3.1   # local Ollama, no key, nothing leaves your machine

export OPENROUTER_API_KEY="sk-or-v1-..."

ontology-anything extract meeting.txt                                    # induces a schema for you
ontology-anything extract notes.md --schema schema.json -m strict        # only the types you defined
ontology-anything extract notes.md --schema schema.json -m open          # same input, schema withheld: diff it against strict
ontology-anything extract orders.txt --schema shop.yaml --model google/gemini-2.5-flash  # any OpenRouter model
ontology-anything extract demo.mp4 -f auto_ontology_mcp -o demo.json     # ready for auto-ontology-mcp
cat report.md | ontology-anything extract - --content-type text/markdown # stdin works too
ontology-anything extract https://example.com/q4.pdf                      # downloads it, then detects the format
ontology-anything extract contracts/ -o contracts.jsonl                   # a whole folder, one JSON line per file
ontology-anything extract examples/mixed/ --offline --merge -f mermaid    # merge a folder into one unified graph
```

## Folders, URLs and stdin

JSON goes to stdout and logs go to stderr (`-v` for progress), so it pipes straight into `jq`. Run `ontology-anything extract --help` to see every flag.

For a folder, the CLI walks every subfolder in path order and writes one line per supported file: `{"file": "sub/a.pdf", "ontology": {...}}`, or `{"file": ..., "error": "..."}` when that file fails. Add `--merge` to combine every extracted file into one unified ontology (linking matching people and records across files by name, alias, email, DOI, UID, or schema keys) and write it in any `-f` output format; when files give one key different values, the first file in path order wins and the other lands in `held` as `conflict`. Table files in the folder (CSV, TSV, Excel, JSON arrays) are read together, as they are in a ZIP, so a foreign key such as `orders.customer_id` links to `customers` across files, with each fact citing its relative path (`sales/orders.csv`); key values with no matching row are counted in `meta.warnings`, not invented. It skips hidden files and unknown extensions, logging each one, and the command fails only when it could not extract any file. For a URL, it downloads at most 512 MB and picks the format from the server's `Content-Type`, the URL's extension and the file's magic bytes.

## Use the converter on its own

`oa-convert` turns a document into located segments without running any model. It is a separate crate in this workspace, so other projects can depend on it alone.

```bash
cargo install --git https://github.com/gogoymh/ontology-anything oa-convert
oa-convert report.pdf --text     # [page 1] ... lines; --json (default) or --jsonl for tools
```

```rust
let doc = oa_convert::convert(&std::fs::read("deck.pptx")?, None)?;
for seg in &doc.segments {
    println!("{} => {:?}", seg.locator.describe(), seg.as_text()); // "slide 2, notes" => Some("...")
}
```
