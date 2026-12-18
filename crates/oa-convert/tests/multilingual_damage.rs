//! No input may panic a parser. Every structured kind (calendars, contacts, maps, chat
//! exports, mailboxes, feeds, subtitles, notebooks, code, SQL, BibTeX), SQLite and media
//! metadata is fed a sample seeded with Korean, Japanese, accented Latin and emoji names,
//! then every char-boundary truncation of it and ~300 token-level mutations (byte-level
//! for binary formats). Each call must return `Ok` or a typed `Err`, never unwind.
//! Every sample is built here; deterministic seeds, no files, no network.

use std::panic::{catch_unwind, AssertUnwindSafe};

use oa_convert::structured::{self, Kind, Lang};
use oa_convert::{media_meta, sqlite};

const MUTATIONS: usize = 300;
/// Truncations per sample, spread evenly over its char boundaries.
const MAX_TRUNCATIONS: usize = 400;

/// Names and tokens that trip byte-offset slicing: multibyte at every width, combining
/// marks, BibTeX/CSV/JSON/XML syntax, and ` and ` next to multibyte text.
const POOL: &[&str] = &[
    "김",
    "민수",
    "이영희",
    "田中",
    "太郎",
    "こんにちは",
    "東京",
    "Müller",
    "Jürgen",
    "Ñúñez",
    "José",
    "Zoë",
    "e\u{301}",
    "🎉",
    "👨‍👩‍👧",
    "🇰🇷",
    " and ",
    " AND ",
    "and",
    ",",
    ", ",
    "{",
    "}",
    "\"",
    "'",
    "@",
    "=",
    "#",
    "%",
    "\\",
    "~",
    "<",
    ">",
    "</",
    "/>",
    ":",
    ";",
    "[",
    "]",
    "\n",
    "\r\n",
    "\t",
    " ",
    "-->",
    "00:00:01,000",
    "2024-01-01",
    "0",
    "-1",
    "999999999999",
    "\u{feff}",
    "\u{0}",
    "\u{fffd}",
    "ß",
    "ı",
    "Ⅻ",
];

/// Deterministic xorshift64*: the same seed gives the same mutations on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Splits text into runs of alphanumerics, runs of whitespace and single other chars,
/// so mutations move whole names and whole syntax tokens.
fn tokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let class = |c: char| {
        if c.is_alphanumeric() {
            0
        } else if c.is_whitespace() {
            1
        } else {
            2
        }
    };
    let mut prev: Option<u8> = None;
    for (i, c) in text.char_indices() {
        let k = class(c);
        if let Some(p) = prev {
            if p != k || k == 2 {
                out.push(&text[start..i]);
                start = i;
            }
        }
        prev = Some(k);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

fn mutate(text: &str, rng: &mut Rng) -> String {
    let mut toks: Vec<String> = tokens(text).into_iter().map(str::to_string).collect();
    for _ in 0..1 + rng.below(3) {
        let n = toks.len();
        let at = rng.below(n);
        let pick = POOL[rng.below(POOL.len())].to_string();
        match rng.below(7) {
            0 if n > 0 => {
                toks.remove(at);
            }
            1 if n > 0 => {
                let t = toks[at].clone();
                toks.insert(at, t);
            }
            2 if n > 1 => toks.swap(at, (at + 1) % n),
            3 if n > 0 => toks[at] = pick,
            4 => toks.insert(at.min(n), pick),
            5 if n > 2 => {
                let end = (at + 1 + rng.below(8)).min(n);
                toks.drain(at..end);
            }
            _ if n > 0 => {
                // Glue a multibyte char right onto a token, inside a field.
                toks[at].push_str(&pick);
            }
            _ => toks.push(pick),
        }
    }
    toks.concat()
}

/// Up to `MAX_TRUNCATIONS` prefixes of `text`, each ending on a char boundary.
fn truncations(text: &str) -> Vec<&str> {
    let ends: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let step = (ends.len() / MAX_TRUNCATIONS).max(1);
    ends.iter().step_by(step).map(|&e| &text[..e]).collect()
}

fn mutate_bytes(data: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut b = data.to_vec();
    for _ in 0..1 + rng.below(4) {
        let n = b.len();
        if n == 0 {
            b.extend_from_slice(POOL[rng.below(POOL.len())].as_bytes());
            continue;
        }
        let at = rng.below(n);
        match rng.below(6) {
            0 => b[at] ^= 1 << rng.below(8),
            1 => b[at] = [0x00, 0xFF, 0x7F, 0x80][rng.below(4)],
            2 => {
                let s = POOL[rng.below(POOL.len())].as_bytes();
                b.splice(at..at, s.iter().copied());
            }
            3 => {
                let end = (at + 1 + rng.below(16)).min(n);
                b.drain(at..end);
            }
            4 => {
                // Overwrite a length or offset field with a huge value.
                let end = (at + 4).min(n);
                for x in &mut b[at..end] {
                    *x = 0xFF;
                }
            }
            _ => {
                let s = POOL[rng.below(POOL.len())].as_bytes();
                let end = (at + s.len()).min(n);
                b[at..end].copy_from_slice(&s[..end - at]);
            }
        }
    }
    b
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic".into())
}

/// Runs `f` over the seed, its truncations and its mutations; returns how many calls
/// panicked, with the first few described.
fn fuzz_text(label: &str, seed: &str, salt: u64, f: impl Fn(&str) -> bool) -> (usize, Vec<String>) {
    let mut inputs: Vec<String> = truncations(seed).into_iter().map(str::to_string).collect();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ salt);
    for _ in 0..MUTATIONS {
        inputs.push(mutate(seed, &mut rng));
    }
    let mut failures = Vec::new();
    for input in &inputs {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(input))) {
            failures.push(format!(
                "{label}: panicked on {} bytes: {} | input: {:?}",
                input.len(),
                panic_text(p),
                input.chars().take(160).collect::<String>()
            ));
        }
    }
    (inputs.len(), failures)
}

fn fuzz_bytes(
    label: &str,
    seed: &[u8],
    salt: u64,
    f: impl Fn(&[u8]) -> bool,
) -> (usize, Vec<String>) {
    let step = (seed.len() / MAX_TRUNCATIONS).max(1);
    let mut inputs: Vec<Vec<u8>> = (0..=seed.len())
        .step_by(step)
        .map(|e| seed[..e].to_vec())
        .collect();
    let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ salt);
    for _ in 0..MUTATIONS {
        inputs.push(mutate_bytes(seed, &mut rng));
    }
    let mut failures = Vec::new();
    for input in &inputs {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(input))) {
            failures.push(format!(
                "{label}: panicked on {} bytes: {}",
                input.len(),
                panic_text(p)
            ));
        }
    }
    (inputs.len(), failures)
}

// ---- samples ---------------------------------------------------------------------------

const BIB: &str = r#"@string{kjp = "한국정보과학회 논문지"}
@article{kim2024,
  title = {한국어 온톨로지 추출: 저자명 {김민수} 사례 🎉},
  author = {김, 민수 and 이, 영희 and 田中, 太郎},
  journal = kjp # " 第3巻",
  year = {2024},
  publisher = {Société Française d'Édition}
}
@inproceedings{muller2023,
  title = "Über die Ontologie von {Zürich} — ein Überblick",
  author = "Müller, Jürgen and Ñúñez, José and Zoë Ångström",
  booktitle = {東京国際会議 予稿集},
  pages = {1--10}
}
@misc{tanaka, author={田中, 太郎}, title={日本語のタイトル ✨}, note={カタカナ}}
"#;

const ICS: &str = "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//테스트//KO\r\nBEGIN:VEVENT\r\nUID:1@ex\r\nDTSTART:20240101T100000Z\r\nDTEND:20240101T110000Z\r\nSUMMARY:주간 회의 🎉 with 田中太郎\r\nLOCATION:서울 강남구 Zürich Straße\r\nORGANIZER;CN=김민수:mailto:minsu@example.kr\r\nATTENDEE;CN=Jürgen Müller:mailto:j@example.de\r\nATTENDEE;CN=José Ñúñez:mailto:jose@example.es\r\nDESCRIPTION:議題: 予算\\, 일정\\n✨\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";

const VCARD: &str = "BEGIN:VCARD\r\nVERSION:3.0\r\nFN:김민수\r\nN:김;민수;;;\r\nORG:한빛 주식회사;연구소\r\nTITLE:수석 연구원 🎓\r\nEMAIL:minsu@example.kr\r\nTEL:+82-10-1234-5678\r\nADR:;;테헤란로 1;서울;;06000;대한민국\r\nEND:VCARD\r\nBEGIN:VCARD\r\nVERSION:3.0\r\nFN:田中 太郎\r\nORG:東京株式会社\r\nEND:VCARD\r\nBEGIN:VCARD\r\nVERSION:4.0\r\nFN:Jürgen Müller\r\nORG:Société Générale\r\nNOTE:Ñúñez 👋\r\nEND:VCARD\r\n";

const GEOJSON: &str = r#"{"type":"FeatureCollection","features":[
{"type":"Feature","properties":{"name":"서울역 🚉","운영":"코레일"},"geometry":{"type":"Point","coordinates":[126.9707,37.5547]}},
{"type":"Feature","properties":{"name":"東京タワー","owner":"日本電波塔"},"geometry":{"type":"LineString","coordinates":[[139.74,35.65],[139.75,35.66]]}},
{"type":"Feature","properties":{"name":"Zürich Hbf","operator":"Müller AG"},"geometry":{"type":"Polygon","coordinates":[[[8.54,47.37],[8.55,47.37],[8.55,47.38],[8.54,47.37]]]}}]}"#;

const GPX: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="테스트">
  <metadata><name>한라산 등반 🥾</name><author><name>김민수</name></author></metadata>
  <wpt lat="33.3617" lon="126.5292"><name>백록담</name><desc>정상 ✨</desc></wpt>
  <wpt lat="35.3606" lon="138.7274"><name>富士山</name></wpt>
  <trk><name>Jürgen's Weg</name><trkseg>
    <trkpt lat="47.37" lon="8.54"><ele>408</ele><time>2024-01-01T10:00:00Z</time></trkpt>
    <trkpt lat="47.38" lon="8.55"><ele>410</ele><time>2024-01-01T10:05:00Z</time></trkpt>
  </trkseg></trk>
</gpx>"#;

const KML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>여행 🗺️</name>
<Placemark><name>경복궁</name><description>조선 궁궐</description><Point><coordinates>126.977,37.579,0</coordinates></Point></Placemark>
<Placemark><name>清水寺</name><LineString><coordinates>135.78,34.99 135.79,35.0</coordinates></LineString></Placemark>
<Placemark><name>Café Müller</name><ExtendedData><Data name="owner"><value>José Ñúñez</value></Data></ExtendedData><Point><coordinates>2.35,48.85</coordinates></Point></Placemark>
</Document></kml>"#;

const SLACK: &str = r#"[
{"type":"message","user":"U01","user_profile":{"real_name":"김민수","display_name":"민수"},"text":"배포 완료했습니다 🎉 <@U02>","ts":"1704067200.000100"},
{"type":"message","user":"U02","user_profile":{"real_name":"田中太郎"},"text":"ありがとうございます！","ts":"1704067260.000200","thread_ts":"1704067200.000100"},
{"type":"message","user":"U03","user_profile":{"real_name":"Jürgen Müller"},"text":"Schön 👍 — Ñúñez agrees","ts":"1704067320.000300"}]"#;

const DISCORD: &str = r#"{"guild":{"id":"1","name":"개발자 모임 🎮"},"channel":{"id":"2","name":"일반","type":"GuildTextChat"},
"messages":[
{"id":"10","type":"Default","timestamp":"2024-01-01T10:00:00+09:00","content":"안녕하세요 👋","author":{"id":"100","name":"김민수","nickname":"민수"}},
{"id":"11","type":"Default","timestamp":"2024-01-01T10:01:00+09:00","content":"こんにちは、田中です","author":{"id":"101","name":"田中太郎"},"reference":{"messageId":"10"}},
{"id":"12","type":"Default","timestamp":"2024-01-01T10:02:00+09:00","content":"Grüße aus Zürich","author":{"id":"102","name":"Jürgen Müller"}}]}"#;

const TELEGRAM: &str = r#"{"name":"가족 단톡 👨‍👩‍👧","type":"private_group","id":42,"messages":[
{"id":1,"type":"message","date":"2024-01-01T10:00:00","date_unixtime":"1704067200","from":"김민수","from_id":"user1","text":"새해 복 많이 받으세요 🎍"},
{"id":2,"type":"message","date":"2024-01-01T10:01:00","from":"田中太郎","from_id":"user2","text":[{"type":"bold","text":"あけまして"},"おめでとう"],"reply_to_message_id":1},
{"id":3,"type":"service","date":"2024-01-01T10:02:00","actor":"José Ñúñez","actor_id":"user3","action":"invite_members","members":["Zoë"]}]}"#;

const KAKAO: &str = "가족 님과 카카오톡 대화\n저장한 날짜 : 2024-01-01 10:00:00\n\n--------------- 2024년 1월 1일 월요일 ---------------\n[김민수] [오전 10:00] 새해 복 많이 받으세요 🎉\n[이영희] [오전 10:01] 고마워요! 田中さんも\n[Jürgen Müller] [오후 1:15] Frohes neues Jahr\n이영희님이 José Ñúñez님을 초대했습니다.\n";

const WHATSAPP: &str = "1/1/24, 10:00 - José Ñúñez: ¡Feliz año! 🎉\n1/1/24, 10:01 - 田中太郎: あけましておめでとう\n1/1/24, 10:02 - 김민수: 새해 복 많이 받으세요\ncontinued line ✨\n1/1/24, 10:03 - Jürgen Müller: <Media omitted>\n";

const MBOX: &str = "From minsu@example.kr Mon Jan  1 10:00:00 2024\nFrom: 김민수 <minsu@example.kr>\nTo: José Ñúñez <jose@example.es>, 田中太郎 <tanaka@example.jp>\nSubject: 회의 일정 🎉\nDate: Mon, 1 Jan 2024 10:00:00 +0900\nMessage-ID: <1@example.kr>\nContent-Type: text/plain; charset=utf-8\n\n안녕하세요, 다음 주 회의입니다.\n>From the archive\n\nFrom tanaka@example.jp Mon Jan  1 11:00:00 2024\nFrom: =?UTF-8?B?55Sw5Lit5aSq6YOO?= <tanaka@example.jp>\nTo: 김민수 <minsu@example.kr>\nSubject: Re: 회의 일정\nIn-Reply-To: <1@example.kr>\nDate: Mon, 1 Jan 2024 11:00:00 +0900\n\n了解です。Jürgen も参加します。\n";

const FEED: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>テックニュース 📰</title><link>https://example.jp</link>
<item><title>김민수, 온톨로지 엔진 공개</title><author>minsu@example.kr (김민수)</author><link>https://example.jp/1</link><pubDate>Mon, 01 Jan 2024 10:00:00 +0900</pubDate><category>기술</category><description>&lt;p&gt;설명 ✨&lt;/p&gt;</description></item>
<item><title>Müller gewinnt den Preis</title><dc:creator>Jürgen Müller</dc:creator><link>https://example.jp/2</link></item>
</channel></rss>"#;

const SUBTITLE: &str = "1\n00:00:01,000 --> 00:00:03,500\n김민수: 안녕하세요, 오늘 회의를 시작하겠습니다 🎤\n\n2\n00:00:04,000 --> 00:00:06,000\n田中太郎: よろしくお願いします\n\n3\n00:00:06,500 --> 00:00:09,000\n<i>Jürgen Müller:</i> Grüße an José Ñúñez ✨\n";

const IPYNB: &str = r##"{"cells":[
{"cell_type":"markdown","metadata":{},"source":["# 매출 분석 📊\n","작성자: 김민수, 田中太郎\n"]},
{"cell_type":"code","execution_count":1,"metadata":{},"outputs":[{"output_type":"stream","name":"stdout","text":["합계: 42 ✨\n"]}],"source":["import pandas as pd\n","from café import müller\n","df = pd.read_csv('매출.csv')\n","def 합계(값):\n","    return sum(값)\n"]}],
"metadata":{"kernelspec":{"name":"python3","language":"python","display_name":"Python 3"}},"nbformat":4,"nbformat_minor":5}"##;

const PYTHON: &str = "\"\"\"모듈 설명: 사용자 관리 🎉 (田中)\"\"\"\nimport os\nfrom café import müller as Müller\n\n\nclass 사용자(Müller):\n    \"\"\"사용자 — Jürgen\"\"\"\n\n    def __init__(self, 이름: str) -> None:\n        self.이름 = 이름\n\n    def 인사(self) -> str:\n        return f\"안녕 {self.이름} 👋\"\n\n\ndef こんにちは(名前):\n    return 사용자(名前).인사()\n";

const RUST: &str = "//! クレート: 온톨로지 🎉\nuse std::collections::HashMap;\n\n/// Jürgen Müller の構造体\npub struct Müller {\n    pub 이름: String,\n    pub tags: HashMap<String, String>,\n}\n\npub trait 인사 {\n    fn 안녕(&self) -> String;\n}\n\nimpl 인사 for Müller {\n    fn 안녕(&self) -> String {\n        format!(\"안녕 {} ✨\", self.이름)\n    }\n}\n\npub enum Ñúñez { José, Zoë }\n";

const SQL: &str = "-- 사용자 테이블 🎉\nCREATE TABLE \"사용자\" (\n  id INTEGER PRIMARY KEY,\n  \"이름\" TEXT NOT NULL,\n  city TEXT\n);\nCREATE TABLE orders (\n  id INTEGER PRIMARY KEY,\n  user_id INTEGER REFERENCES \"사용자\"(id),\n  item TEXT\n);\nINSERT INTO \"사용자\" VALUES (1, '김민수', '서울'), (2, '田中太郎', '東京'), (3, 'Jürgen Müller', 'Zürich');\nINSERT INTO orders (id, user_id, item) VALUES (10, 1, '커피 ☕'), (11, 3, 'Käse');\n";

fn structured_samples() -> Vec<(&'static str, Kind, &'static str)> {
    vec![
        ("bibtex", Kind::BibTex, BIB),
        ("ics", Kind::Ics, ICS),
        ("vcard", Kind::Vcard, VCARD),
        ("geojson", Kind::GeoJson, GEOJSON),
        ("gpx", Kind::Gpx, GPX),
        ("kml", Kind::Kml, KML),
        ("slack", Kind::Slack, SLACK),
        ("discord", Kind::Discord, DISCORD),
        ("telegram", Kind::Telegram, TELEGRAM),
        ("kakaotalk", Kind::KakaoTalk, KAKAO),
        ("whatsapp", Kind::WhatsApp, WHATSAPP),
        ("mbox", Kind::Mbox, MBOX),
        ("feed", Kind::Feed, FEED),
        ("subtitle", Kind::Subtitle, SUBTITLE),
        ("ipynb", Kind::Ipynb, IPYNB),
        ("python", Kind::Code(Lang::Python), PYTHON),
        ("rust", Kind::Code(Lang::Rust), RUST),
        ("sql", Kind::Sql, SQL),
    ]
}

// ---- SQLite and media built as bytes ---------------------------------------------------

fn varint(mut v: u64, out: &mut Vec<u8>) {
    // Values here stay far below 2^56, so the 9-byte form is never needed.
    let mut tmp = Vec::new();
    tmp.push((v & 0x7F) as u8);
    v >>= 7;
    while v > 0 {
        tmp.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    tmp.reverse();
    out.extend_from_slice(&tmp);
}

enum Val<'a> {
    Int(u8),
    Text(&'a str),
    Null,
}

fn record(vals: &[Val]) -> Vec<u8> {
    let mut types = Vec::new();
    let mut body = Vec::new();
    for v in vals {
        match v {
            Val::Int(i) => {
                varint(1, &mut types);
                body.push(*i);
            }
            Val::Text(s) => {
                varint(s.len() as u64 * 2 + 13, &mut types);
                body.extend_from_slice(s.as_bytes());
            }
            Val::Null => varint(0, &mut types),
        }
    }
    let mut out = Vec::new();
    varint(types.len() as u64 + 1, &mut out);
    out.extend(types);
    out.extend(body);
    out
}

/// One leaf table b-tree page holding `rows` (rowid, record), `header` bytes in front.
fn leaf_page(page_size: usize, header: usize, rows: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let mut page = vec![0u8; page_size];
    let mut content_at = page_size;
    let mut pointers = Vec::new();
    for (rowid, rec) in rows {
        let mut cell = Vec::new();
        varint(rec.len() as u64, &mut cell);
        varint(*rowid, &mut cell);
        cell.extend_from_slice(rec);
        content_at -= cell.len();
        page[content_at..content_at + cell.len()].copy_from_slice(&cell);
        pointers.push(content_at as u16);
    }
    page[header] = 0x0D;
    page[header + 3..header + 5].copy_from_slice(&(rows.len() as u16).to_be_bytes());
    page[header + 5..header + 7].copy_from_slice(&(content_at as u16).to_be_bytes());
    for (i, p) in pointers.iter().enumerate() {
        let at = header + 8 + i * 2;
        page[at..at + 2].copy_from_slice(&p.to_be_bytes());
    }
    page
}

/// A two-page UTF-8 SQLite database: one `people` table with multilingual rows.
fn sqlite_db() -> Vec<u8> {
    const PS: usize = 1024;
    let sql = "CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, city TEXT, note TEXT)";
    let master = record(&[
        Val::Text("table"),
        Val::Text("people"),
        Val::Text("people"),
        Val::Int(2),
        Val::Text(sql),
    ]);
    let mut page1 = leaf_page(PS, 100, &[(1, master)]);
    page1[..16].copy_from_slice(b"SQLite format 3\0");
    page1[16..18].copy_from_slice(&(PS as u16).to_be_bytes());
    page1[18] = 1;
    page1[19] = 1;
    page1[21] = 64;
    page1[22] = 32;
    page1[23] = 32;
    page1[24..28].copy_from_slice(&1u32.to_be_bytes());
    page1[28..32].copy_from_slice(&2u32.to_be_bytes());
    page1[40..44].copy_from_slice(&1u32.to_be_bytes());
    page1[44..48].copy_from_slice(&4u32.to_be_bytes());
    page1[56..60].copy_from_slice(&1u32.to_be_bytes());
    page1[92..96].copy_from_slice(&1u32.to_be_bytes());
    page1[96..100].copy_from_slice(&3_045_000u32.to_be_bytes());
    let rows: Vec<(u64, Vec<u8>)> = [
        ("김민수", "서울", "팀장 🎉"),
        ("田中太郎", "東京", "エンジニア"),
        ("Jürgen Müller", "Zürich", "Grüße"),
        ("José Ñúñez", "Málaga", "👋"),
    ]
    .iter()
    .enumerate()
    .map(|(i, (n, c, note))| {
        (
            i as u64 + 1,
            record(&[Val::Null, Val::Text(n), Val::Text(c), Val::Text(note)]),
        )
    })
    .collect();
    let page2 = leaf_page(PS, 0, &rows);
    [page1, page2].concat()
}

fn syncsafe(n: usize) -> [u8; 4] {
    [
        (n >> 21) as u8 & 0x7F,
        (n >> 14) as u8 & 0x7F,
        (n >> 7) as u8 & 0x7F,
        n as u8 & 0x7F,
    ]
}

/// An MP3 whose ID3v2.4 frames carry Korean, Japanese, German and emoji text.
fn mp3() -> Vec<u8> {
    let mut body = Vec::new();
    for (id, text) in [
        ("TIT2", "밤의 항구 🌃"),
        ("TPE1", "김민수 & 田中太郎"),
        ("TALB", "Grüße aus Zürich"),
        ("TCOM", "José Ñúñez"),
        ("TCON", "ジャズ"),
        ("TDRC", "2023"),
    ] {
        let mut f = vec![3u8];
        f.extend_from_slice(text.as_bytes());
        body.extend_from_slice(id.as_bytes());
        body.extend_from_slice(&syncsafe(f.len()));
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&f);
    }
    let mut out = vec![b'I', b'D', b'3', 4, 0, 0];
    out.extend_from_slice(&syncsafe(body.len()));
    out.extend_from_slice(&body);
    out.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
    out.resize(out.len() + 200, 0);
    out
}

/// A JPEG with a little-endian EXIF block whose Artist and Copyright hold UTF-8 names.
fn jpeg() -> Vec<u8> {
    let entries: [(u16, &str); 4] = [
        (0x010F, "Canon"),
        (0x0110, "EOS R5"),
        (0x013B, "김민수 / 田中太郎"),
        (0x8298, "© 2024 Jürgen Müller 📷"),
    ];
    let ifd_len = 2 + entries.len() * 12 + 4;
    let mut data_at = 8 + ifd_len;
    let mut tiff = b"II".to_vec();
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    let mut data = Vec::new();
    for (tag, s) in entries {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&(b.len() as u32).to_le_bytes());
        tiff.extend_from_slice(&(data_at as u32).to_le_bytes());
        data_at += b.len();
        data.extend(b);
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff.extend(data);
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend(tiff);
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xE1];
    out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
    out.extend(app1);
    out.extend_from_slice(&[0xFF, 0xC0, 0, 11, 8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
    out.extend_from_slice(&[0xFF, 0xDA, 0, 2, 0xFF, 0xD9]);
    out
}

// ---- tests -----------------------------------------------------------------------------

fn people(text: &str) -> Vec<String> {
    let ex = structured::extract(text, Kind::BibTex, None).expect("bibtex reads");
    ex.graph
        .nodes
        .iter()
        .filter(|n| n.kind == "Person")
        .map(|n| n.name.clone())
        .collect()
}

#[test]
fn plain_bibtex_with_korean_japanese_and_german_names_reads_every_author() {
    let ko = people("@article{k, author={김, 민수 and 이, 영희}, title={x}}");
    assert_eq!(ko, vec!["민수 김", "영희 이"]);
    let ja = people("@article{j, author={田中, 太郎}, title={x}}");
    assert_eq!(ja, vec!["太郎 田中"]);
    let de = people("@article{d, author={Müller, Jürgen and Ñúñez, José}, title={x}}");
    assert_eq!(de, vec!["Jürgen Müller", "José Ñúñez"]);
    // ASCII names keep the same shape.
    let en = people("@article{e, author={Park, Alice and Sol, Naru}, title={x}}");
    assert_eq!(en, vec!["Alice Park", "Naru Sol"]);
    // ` and ` right next to multibyte text, in any case, still splits.
    let tight = people("@article{t, author={김민수 AND 田中太郎 and Zoë}, title={x}}");
    assert_eq!(tight, vec!["김민수", "田中太郎", "Zoë"]);
}

#[test]
fn bibtex_titles_and_venues_keep_multilingual_text_and_lines() {
    let ex = structured::extract(BIB, Kind::BibTex, None).unwrap();
    let node = |kind: &str, name: &str| {
        ex.graph
            .nodes
            .iter()
            .find(|n| n.kind == kind && n.name == name)
            .unwrap_or_else(|| panic!("missing {kind} {name}: {:?}", ex.graph.nodes))
    };
    let kim = node("Publication", "한국어 온톨로지 추출: 저자명 김민수 사례 🎉");
    assert_eq!(kim.cites[0].at.line, Some(2));
    let muller = node(
        "Publication",
        "Über die Ontologie von Zürich — ein Überblick",
    );
    assert_eq!(muller.cites[0].at.line, Some(9));
    let tanaka = node("Publication", "日本語のタイトル ✨");
    assert_eq!(tanaka.cites[0].at.line, Some(15));
    node("Venue", "한국정보과학회 논문지 第3巻");
    node("Venue", "東京国際会議 予稿集");
    node("Organization", "Société Française d'Édition");
    for p in [
        "민수 김",
        "영희 이",
        "太郎 田中",
        "Jürgen Müller",
        "José Ñúñez",
        "Zoë Ångström",
    ] {
        node("Person", p);
    }
    // A title cut off mid-value (no closing brace) keeps its text up to the end.
    let cut = structured::extract("@misc{c, title={한국어 제목 아", Kind::BibTex, None).unwrap();
    assert!(cut.graph.nodes.iter().any(|n| n.name == "한국어 제목 아"));
}

#[test]
fn every_structured_kind_survives_multilingual_damage() {
    let mut total = 0;
    let mut failures = Vec::new();
    for (i, (label, kind, seed)) in structured_samples().into_iter().enumerate() {
        let clean = catch_unwind(|| structured::extract(seed, kind, Some("sample")));
        match clean {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => failures.push(format!("{label}: clean seed did not read: {e}")),
            Err(p) => failures.push(format!("{label}: clean seed panicked: {}", panic_text(p))),
        }
        let (n, f) = fuzz_text(label, seed, i as u64 + 1, |t| {
            structured::extract(t, kind, Some("sample")).is_ok()
        });
        total += n;
        failures.extend(f);
    }
    assert!(total > 18 * MUTATIONS, "only {total} calls");
    assert!(
        failures.is_empty(),
        "{} of {total} calls failed:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn sql_sample_rows_become_entities_with_their_multilingual_names() {
    let g = structured::extract(SQL, Kind::Sql, Some("sample.sql"))
        .expect("SQL sample reads")
        .graph;
    let rows = |kind: &str| {
        let mut v: Vec<(String, u32)> = g
            .nodes
            .iter()
            .filter(|n| n.kind == kind)
            .map(|n| (n.name.clone(), n.cites[0].at.line.unwrap()))
            .collect();
        v.sort();
        v
    };
    // `이름` names a row like `name` does; the orders have no name column.
    assert_eq!(
        rows("사용자"),
        [
            ("Jürgen Müller".to_string(), 12),
            ("田中太郎".to_string(), 12),
            ("김민수".to_string(), 12)
        ]
    );
    assert_eq!(
        rows("Order"),
        [("Order 10".to_string(), 13), ("Order 11".to_string(), 13)]
    );
    let name = |k: &str| g.nodes.iter().find(|n| n.key == k).unwrap().name.as_str();
    let mut has_user: Vec<(&str, &str)> = g
        .edges
        .iter()
        .filter(|e| e.kind == "HAS_USER")
        .map(|e| (name(&e.from), name(&e.to)))
        .collect();
    has_user.sort();
    assert_eq!(
        has_user,
        [("Order 10", "김민수"), ("Order 11", "Jürgen Müller")]
    );
    let coffee = g.nodes.iter().find(|n| n.name == "Order 10").unwrap();
    assert_eq!(coffee.props["item"], "커피 ☕");
    assert!(g.warnings.is_empty(), "{:?}", g.warnings);
}

#[test]
fn sqlite_survives_truncation_and_byte_damage() {
    let db = sqlite_db();
    let g = sqlite::extract(&db, Some("people.sqlite")).expect("built database reads");
    assert!(
        g.nodes.iter().any(|n| n.name.contains("김민수")),
        "row names kept: {:?}",
        g.nodes.iter().map(|n| &n.name).collect::<Vec<_>>()
    );
    let (n, failures) = fuzz_bytes("sqlite", &db, 101, |b| {
        sqlite::extract(b, Some("people.sqlite")).is_ok()
    });
    assert!(
        failures.is_empty(),
        "{} of {n}:\n{}",
        failures.len(),
        failures[..failures.len().min(12)].join("\n")
    );
}

#[test]
fn media_metadata_survives_truncation_and_byte_damage() {
    let mut failures = Vec::new();
    let mut total = 0;
    for (i, (label, seed)) in [("mp3", mp3()), ("jpeg", jpeg())].into_iter().enumerate() {
        let meta = media_meta::read(&seed).unwrap_or_else(|e| panic!("{label} reads: {e:?}"));
        assert!(!meta.is_empty(), "{label} has metadata");
        let (n, f) = fuzz_bytes(label, &seed, 202 + i as u64, |b| {
            media_meta::read(b).is_ok()
        });
        total += n;
        failures.extend(f);
    }
    assert!(
        failures.is_empty(),
        "{} of {total}:\n{}",
        failures.len(),
        failures[..failures.len().min(12)].join("\n")
    );
}
