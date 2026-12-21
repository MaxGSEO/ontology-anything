//! Chat exports: Slack (export JSON), Discord (DiscordChatExporter JSON), KakaoTalk and
//! WhatsApp (text exports, Korean and English). Each message becomes a `Message` posted
//! by a `Person` in a `Conversation`, replies point at their parent, and every fact cites
//! the message's line or JSON index and its timestamp.

use std::collections::HashMap;

use serde_json::Value;
use tracing::{debug, info};

use crate::graph::Graph;
use crate::structured::{Extracted, Kind};
use crate::Locator;

/// Year, month, day.
type Ymd = (u32, u32, u32);
/// Hour, minute and (when written) second.
type Hms = (u32, u32, Option<u32>);

/// Longest message text kept as a property, in characters.
const MAX_TEXT: usize = 500;

/// One message, whatever the export format.
#[derive(Debug, Clone, Default)]
struct Msg {
    id: String,
    author: String,
    text: String,
    /// ISO 8601 (`2024-01-05T09:15` or `...Z` when the export gives UTC).
    at: String,
    /// Id of the message this one replies to.
    parent: Option<String>,
    mentions: Vec<String>,
    loc: Locator,
    quote: String,
}

fn clip(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Builds the graph shared by every chat format.
fn build(kind: Kind, conversation: &str, msgs: Vec<Msg>, file: Option<&str>) -> Extracted {
    let mut g = Graph::default();
    let first = msgs.first().map(|m| m.loc.clone()).unwrap_or_default();
    let conv = g.node(
        format!("conv:{conversation}"),
        "Conversation",
        conversation,
        &first,
        msgs.first().map_or("", |m| m.quote.as_str()),
    );
    g.prop(&conv, "platform", kind.name());
    let mut by_id: HashMap<String, (String, String)> = HashMap::new();
    let mut seen_names: HashMap<String, usize> = HashMap::new();
    let mut people: HashMap<String, String> = HashMap::new();
    for m in &msgs {
        let pk = g.node(
            format!("person:{}", m.author),
            "Person",
            &m.author,
            &m.loc,
            &m.quote,
        );
        people.insert(m.author.to_lowercase(), pk.clone());
        g.edge("PARTICIPATES_IN", &pk, &conv, &m.loc, &m.quote);
        let base = format!("{} {}", m.author, m.at);
        let n = seen_names.entry(base.clone()).or_insert(0);
        *n += 1;
        let name = if *n == 1 {
            base
        } else {
            format!("{base} #{n}")
        };
        let mk = g.node(format!("msg:{}", m.id), "Message", &name, &m.loc, &m.quote);
        g.prop(&mk, "text", clip(m.text.trim(), MAX_TEXT));
        g.prop(&mk, "timestamp", m.at.as_str());
        g.prop(&mk, "author", m.author.as_str());
        g.edge("POSTED", &pk, &mk, &m.loc, &m.quote);
        g.edge("POSTED_IN", &mk, &conv, &m.loc, &m.quote);
        by_id.insert(m.id.clone(), (mk, pk));
    }
    for m in &msgs {
        let Some((mk, pk)) = by_id.get(&m.id).cloned() else {
            continue;
        };
        if let Some((parent_k, parent_p)) = m.parent.as_ref().and_then(|p| by_id.get(p)).cloned() {
            g.edge("REPLIES_TO", &mk, &parent_k, &m.loc, &m.quote);
            g.edge("REPLIED_TO", &pk, &parent_p, &m.loc, &m.quote);
        }
        for who in &m.mentions {
            let target = match people.get(&who.to_lowercase()) {
                Some(k) => k.clone(),
                None => g.node(format!("person:{who}"), "Person", who, &m.loc, &m.quote),
            };
            g.edge("MENTIONS", &mk, &target, &m.loc, &m.quote);
        }
    }
    info!(
        kind = kind.name(),
        file = file.unwrap_or(""),
        conversation,
        messages = msgs.len(),
        people = people.len(),
        "chat export read"
    );
    Extracted {
        graph: g,
        prose: Vec::new(),
        title: Some(conversation.to_string()),
    }
}

// ---------------------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------------------

/// Civil date of a day count since 1970-01-01 (Howard Hinnant's algorithm).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `1700000000.000100` (Unix seconds) as `2023-11-14T22:13:20Z`.
fn unix_iso(ts: &str) -> Option<String> {
    let secs: i64 = ts.split('.').next()?.parse().ok()?;
    let (y, m, d) = civil(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400);
    Some(format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        s / 3600,
        s % 3600 / 60,
        s % 60
    ))
}

fn iso(y: u32, mo: u32, d: u32, h: u32, mi: u32, s: Option<u32>) -> String {
    match s {
        Some(s) => format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}"),
        None => format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}"),
    }
}

const MONTHS: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];

fn month_named(w: &str) -> Option<u32> {
    let w = w.trim_end_matches('.').to_ascii_lowercase();
    if w.len() < 3 {
        return None;
    }
    MONTHS
        .iter()
        .position(|m| w.starts_with(m))
        .map(|i| i as u32 + 1)
}

/// Numbers in `s`, in order.
fn numbers(s: &str) -> Vec<u32> {
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|p| !p.is_empty() && p.len() <= 4)
        .filter_map(|p| p.parse().ok())
        .collect()
}

/// A date: `2024년 1월 5일 금요일`, `2024. 1. 5.`, `Friday, January 5, 2024`, `Jan 5, 2024`.
fn parse_date(s: &str) -> Option<(u32, u32, u32)> {
    let s = s.trim();
    if s.contains('년') && s.contains('월') {
        let n = numbers(s);
        return (n.len() >= 3).then(|| (n[0], n[1], n[2]));
    }
    let named = s.split(|c: char| !c.is_alphabetic()).find_map(month_named);
    if let Some(m) = named {
        let n = numbers(s);
        let year = n.iter().copied().find(|v| *v >= 1900)?;
        let day = n.iter().copied().find(|v| (1..=31).contains(v))?;
        return Some((year, m, day));
    }
    let n = numbers(s);
    if n.len() == 3 && n[0] >= 1900 && (1..=12).contains(&n[1]) && (1..=31).contains(&n[2]) {
        return Some((n[0], n[1], n[2]));
    }
    None
}

/// A clock time: `오전 9:15`, `오후 1:02`, `9:15 AM`, `21:15`, `9:15:04 PM`.
fn parse_time(s: &str) -> Option<(u32, u32, Option<u32>)> {
    let s = s.trim().replace(['\u{202f}', '\u{a0}'], " ");
    let pm = s.contains("오후") || s.to_ascii_uppercase().contains("PM");
    let am = s.contains("오전") || s.to_ascii_uppercase().contains("AM");
    let digits: String = s
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == ':')
        .collect();
    let mut it = digits.split(':').filter(|p| !p.is_empty());
    let mut h: u32 = it.next()?.parse().ok()?;
    let mi: u32 = it.next()?.parse().ok()?;
    let sec: Option<u32> = it.next().and_then(|v| v.parse().ok());
    if h > 23 || mi > 59 {
        return None;
    }
    if pm && h < 12 {
        h += 12;
    }
    if am && h == 12 {
        h = 0;
    }
    Some((h, mi, sec))
}

// ---------------------------------------------------------------------------------------
// Sniffing
// ---------------------------------------------------------------------------------------

/// Slack (an array of messages with `ts`) or Discord (an object with `messages` and
/// `channel`).
pub(crate) fn sniff_json(head: &str) -> Option<Kind> {
    let probe = crate::structured::head_probe(head, 4096);
    if probe.starts_with('[') {
        let slackish = probe.contains("\"ts\"")
            && (probe.contains("\"type\": \"message\"")
                || probe.contains("\"type\":\"message\"")
                || probe.contains("\"user\""));
        if slackish {
            let v: Value = serde_json::from_str(head).ok()?;
            let arr = v.as_array()?;
            let first = arr.iter().find(|m| m.is_object())?;
            return (first.get("ts").is_some()
                && (first.get("text").is_some() || first.get("user").is_some()))
            .then_some(Kind::Slack);
        }
        return None;
    }
    if probe.contains("\"messages\"")
        && (probe.contains("\"guild\"") || probe.contains("\"channel\""))
    {
        let v: Value = serde_json::from_str(head).ok()?;
        let msgs = v.get("messages")?.as_array()?;
        let ok = v.get("channel").is_some()
            && msgs
                .iter()
                .take(3)
                .all(|m| m.get("author").is_some() && m.get("timestamp").is_some());
        return ok.then_some(Kind::Discord);
    }
    // Telegram Desktop export JSON: `{"name": "...", "type": "personal_chat"|"...", "messages": [...]}`
    if probe.contains("\"messages\"") && probe.contains("\"type\"") {
        let v: Value = serde_json::from_str(head).ok()?;
        let ty = v.get("type").and_then(Value::as_str).unwrap_or("");
        let msgs = v.get("messages")?.as_array()?;
        let looks_tg_type = ty.contains("chat")
            || ty.contains("group")
            || ty.contains("channel")
            || ty == "saved_messages";
        let ok = looks_tg_type
            && msgs.iter().take(5).any(|m| {
                m.get("id").is_some()
                    && (m.get("date").is_some() || m.get("date_unixtime").is_some())
                    && m.get("text").is_some()
            });
        if ok {
            return Some(Kind::Telegram);
        }
    }
    None
}

/// KakaoTalk macOS CSV export opens with `Date,User,Message`.
pub(crate) fn is_kakao_csv(head: &str) -> bool {
    let first = head.lines().next().unwrap_or("").trim().trim_matches('"');
    if !first.eq_ignore_ascii_case("Date,User,Message") {
        return false;
    }
    head.lines().skip(1).take(5).any(|l| {
        let t = l.trim();
        t.len() >= 19
            && t.as_bytes()[..4].iter().all(u8::is_ascii_digit)
            && t.as_bytes().get(4) == Some(&b'-')
            && t.contains(',')
    })
}

/// KakaoTalk or WhatsApp text export, when most of the first lines are message lines.
pub(crate) fn sniff_text(head: &str) -> Option<Kind> {
    if is_kakao_csv(head) {
        return Some(Kind::KakaoTalk);
    }
    let lines: Vec<&str> = head
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(60)
        .collect();
    if lines.is_empty() {
        return None;
    }
    let kakao_header = lines.iter().take(3).any(|l| {
        l.contains("카카오톡 대화") || l.starts_with("Talk_") || l.contains("KakaoTalk Chats")
    });
    let (mut kakao, mut whatsapp) = (0usize, 0usize);
    for l in &lines {
        if kakao_line(l).is_some() || kakao_date_line(l).is_some() {
            kakao += 1;
        }
        if whatsapp_line(l).is_some() {
            whatsapp += 1;
        }
    }
    let enough = |hits: usize| hits >= 3 && hits * 10 >= lines.len() * 3;
    let kind = if (kakao_header && kakao >= 1) || (enough(kakao) && kakao >= whatsapp) {
        Some(Kind::KakaoTalk)
    } else if enough(whatsapp) {
        Some(Kind::WhatsApp)
    } else {
        None
    };
    debug!(kakao, whatsapp, lines = lines.len(), kind = ?kind, "chat text sniffed");
    kind
}

// ---------------------------------------------------------------------------------------
// Slack
// ---------------------------------------------------------------------------------------

fn slack_name(m: &Value, users: &HashMap<String, String>) -> Option<String> {
    let prof = m.get("user_profile");
    let pick = |v: Option<&Value>| {
        v.and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    pick(prof.and_then(|p| p.get("real_name")))
        .or_else(|| pick(prof.and_then(|p| p.get("display_name"))))
        .or_else(|| pick(m.get("user_name")))
        .or_else(|| pick(m.get("username")))
        .or_else(|| {
            let id = m.get("user").and_then(Value::as_str)?;
            Some(users.get(id).cloned().unwrap_or_else(|| id.to_string()))
        })
}

/// Channel name from an export path: `general/2024-01-05.json` -> `general`.
fn channel_from_path(file: Option<&str>) -> Option<String> {
    let f = file?.replace('\\', "/");
    let mut parts: Vec<&str> = f.split('/').filter(|p| !p.is_empty()).collect();
    parts.pop()?;
    parts.pop().map(|p| format!("#{p}"))
}

pub(crate) fn slack(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let v: Value = serde_json::from_str(text).map_err(|e| crate::malformed("slack", e))?;
    let arr = v
        .as_array()
        .ok_or_else(|| crate::malformed("slack", "not a message array"))?;
    // User ids to names, from messages that carry a profile.
    let mut users: HashMap<String, String> = HashMap::new();
    for m in arr {
        if let (Some(id), Some(n)) = (
            m.get("user").and_then(Value::as_str),
            m.get("user_profile")
                .and_then(|p| p.get("real_name").or_else(|| p.get("display_name")))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty()),
        ) {
            users.insert(id.to_string(), n.to_string());
        }
    }
    let mut msgs = Vec::new();
    for (i, m) in arr.iter().enumerate() {
        let Some(ts) = m.get("ts").and_then(Value::as_str) else {
            continue;
        };
        if m.get("subtype")
            .and_then(Value::as_str)
            .is_some_and(|s| s.ends_with("_join") || s.ends_with("_leave"))
        {
            debug!(index = i, "slack join/leave event skipped");
            continue;
        }
        let Some(author) = slack_name(m, &users) else {
            continue;
        };
        let body = m.get("text").and_then(Value::as_str).unwrap_or("");
        let at = unix_iso(ts).unwrap_or_else(|| ts.to_string());
        let thread = m
            .get("thread_ts")
            .and_then(Value::as_str)
            .filter(|t| *t != ts)
            .map(str::to_string);
        let mut mentions = Vec::new();
        for part in body.split("<@").skip(1) {
            if let Some(id) = part.split(['>', '|']).next() {
                mentions.push(users.get(id).cloned().unwrap_or_else(|| id.to_string()));
            }
        }
        let text = replace_mentions(body, &users);
        msgs.push(Msg {
            id: ts.to_string(),
            author: author.clone(),
            text: text.clone(),
            at: at.clone(),
            parent: thread.clone(),
            mentions,
            loc: Locator {
                timestamp: Some(at),
                thread: thread
                    .as_deref()
                    .map(|t| unix_iso(t).unwrap_or_else(|| t.to_string())),
                pointer: Some(format!("/{i}")),
                ..Locator::default()
            },
            quote: format!("{author}: {}", clip(&text, 200)),
        });
    }
    if msgs.is_empty() {
        return Err(crate::Error::Empty("slack"));
    }
    let conv = channel_from_path(file).unwrap_or_else(|| "Slack channel".to_string());
    Ok(build(Kind::Slack, &conv, msgs, file))
}

fn replace_mentions(body: &str, users: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(body.len());
    let mut rest = body;
    while let Some(i) = rest.find("<@") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        match after.find('>') {
            Some(j) => {
                let id = after[..j].split('|').next().unwrap_or("");
                out.push('@');
                out.push_str(users.get(id).map(String::as_str).unwrap_or(id));
                rest = &after[j + 1..];
            }
            None => {
                out.push_str(&rest[i..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

// ---------------------------------------------------------------------------------------
// Discord (DiscordChatExporter)
// ---------------------------------------------------------------------------------------

fn discord_author(a: &Value) -> Option<String> {
    ["nickname", "name"]
        .iter()
        .find_map(|k| {
            a.get(*k)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        })
        .map(|s| s.trim().to_string())
}

pub(crate) fn discord(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let v: Value = serde_json::from_str(text).map_err(|e| crate::malformed("discord", e))?;
    let arr = v
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| crate::malformed("discord", "no messages array"))?;
    let channel = v
        .pointer("/channel/name")
        .and_then(Value::as_str)
        .map(|c| format!("#{c}"))
        .unwrap_or_else(|| "Discord channel".to_string());
    let guild = v.pointer("/guild/name").and_then(Value::as_str);
    let mut times: HashMap<String, String> = HashMap::new();
    for m in arr {
        if let (Some(id), Some(ts)) = (
            m.get("id").and_then(Value::as_str),
            m.get("timestamp").and_then(Value::as_str),
        ) {
            times.insert(id.to_string(), ts.to_string());
        }
    }
    let mut msgs = Vec::new();
    for (i, m) in arr.iter().enumerate() {
        let Some(author) = m.get("author").and_then(discord_author) else {
            continue;
        };
        let at = m
            .get("timestamp")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let id = m
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("#{i}"));
        let parent = m
            .pointer("/reference/messageId")
            .and_then(Value::as_str)
            .map(str::to_string);
        let body = m
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mentions = m
            .get("mentions")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(discord_author).collect())
            .unwrap_or_default();
        msgs.push(Msg {
            id,
            author: author.clone(),
            quote: format!("{author}: {}", clip(&body, 200)),
            text: body,
            loc: Locator {
                timestamp: Some(at.clone()),
                thread: parent.as_ref().and_then(|p| times.get(p).cloned()),
                pointer: Some(format!("/messages/{i}")),
                ..Locator::default()
            },
            at,
            parent,
            mentions,
        });
    }
    if msgs.is_empty() {
        return Err(crate::Error::Empty("discord"));
    }
    let first = msgs[0].loc.clone();
    let mut out = build(Kind::Discord, &channel, msgs, file);
    if let Some(gname) = guild {
        let g = &mut out.graph;
        let sk = g.node(format!("server:{gname}"), "Server", gname, &first, gname);
        let ck = format!("conv:{channel}");
        g.edge("PART_OF", &ck, &sk, &first, &format!("{gname} {channel}"));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Telegram Desktop JSON export
// ---------------------------------------------------------------------------------------

fn telegram_text_and_mentions(val: &Value) -> (String, Vec<String>) {
    match val {
        Value::String(s) => (s.clone(), Vec::new()),
        Value::Array(items) => {
            let mut text = String::new();
            let mut mentions = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => text.push_str(s),
                    Value::Object(map) => {
                        let piece = map.get("text").and_then(Value::as_str).unwrap_or("");
                        text.push_str(piece);
                        if map.get("type").and_then(Value::as_str) == Some("mention") {
                            let who = piece.trim_start_matches('@').trim();
                            if !who.is_empty() {
                                mentions.push(who.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
            (text, mentions)
        }
        _ => (String::new(), Vec::new()),
    }
}

pub(crate) fn telegram(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let v: Value = serde_json::from_str(text).map_err(|e| crate::malformed("telegram", e))?;
    let arr = v
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| crate::malformed("telegram", "no messages array"))?;
    let conv = v
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| file_stem(file))
        .unwrap_or_else(|| "Telegram chat".to_string());
    let mut times: HashMap<String, String> = HashMap::new();
    for m in arr {
        let id = m.get("id").map(|x| match x {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => String::new(),
        });
        if let (Some(id), Some(dt)) = (
            id.filter(|s| !s.is_empty()),
            m.get("date").and_then(Value::as_str),
        ) {
            times.insert(id, dt.to_string());
        }
    }
    let mut msgs = Vec::new();
    for (i, m) in arr.iter().enumerate() {
        if m.get("type").and_then(Value::as_str) == Some("service") {
            continue;
        }
        let author = m
            .get("from")
            .or_else(|| m.get("actor"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let Some(author) = author else {
            continue;
        };
        let id = m
            .get("id")
            .map(|x| match x {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                _ => format!("#{i}"),
            })
            .unwrap_or_else(|| format!("#{i}"));
        let at = m
            .get("date")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                m.get("date_unixtime")
                    .and_then(Value::as_str)
                    .and_then(unix_iso)
            })
            .unwrap_or_default();
        let parent = m.get("reply_to_message_id").and_then(|x| match x {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        let (body, mentions) = m
            .get("text")
            .map(telegram_text_and_mentions)
            .unwrap_or_default();
        msgs.push(Msg {
            id,
            author: author.clone(),
            quote: format!("{author}: {}", clip(&body, 200)),
            text: body,
            loc: Locator {
                timestamp: (!at.is_empty()).then(|| at.clone()),
                thread: parent.as_ref().and_then(|p| times.get(p).cloned()),
                pointer: Some(format!("/messages/{i}")),
                ..Locator::default()
            },
            at,
            parent,
            mentions,
        });
    }
    if msgs.is_empty() {
        return Err(crate::Error::Empty("telegram"));
    }
    Ok(build(Kind::Telegram, &conv, msgs, file))
}

// ---------------------------------------------------------------------------------------
// KakaoTalk
// ---------------------------------------------------------------------------------------

/// `--------------- 2024년 1월 5일 금요일 ---------------`, `2024년 1월 5일 금요일` or
/// `--------------- Friday, January 5, 2024 ---------------`.
fn kakao_date_line(l: &str) -> Option<(u32, u32, u32)> {
    let t = l.trim().trim_matches('-').trim();
    if t.contains(',') && t.contains(" : ") {
        return None;
    }
    let dashed = l.trim().starts_with("---");
    let korean = t.ends_with('일') || t.ends_with("요일");
    if !(dashed || korean) {
        return None;
    }
    parse_date(t)
}

/// PC: `[name] [오전 9:15] text` / `[name] [9:15 AM] text`.
/// Mobile: `2024년 1월 5일 오전 9:15, name : text`, `2024. 1. 5. 오전 9:15, name : text`,
/// `January 5, 2024 at 9:15 AM, name : text`.
fn kakao_line(l: &str) -> Option<(Option<Ymd>, Hms, String, String)> {
    if let Some(rest) = l.strip_prefix('[') {
        let (name, rest) = rest.split_once("] [")?;
        let (time, text) = rest.split_once(']')?;
        let t = parse_time(time)?;
        return Some((None, t, name.trim().to_string(), text.trim().to_string()));
    }
    let (head, text) = l.split_once(" : ")?;
    let (when, name) = head.rsplit_once(", ")?;
    // The time is the last `h:mm` group with its 오전/오후/AM/PM marker.
    let colon = when.rfind(':')?;
    let start = when[..colon]
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| i + 1);
    let mut date_part = &when[..start];
    let mut time_part = when[start..].to_string();
    for marker in ["오전", "오후"] {
        if let Some(p) = date_part.trim_end().strip_suffix(marker) {
            date_part = p;
            time_part = format!("{marker} {time_part}");
        }
    }
    let date_part = date_part
        .trim()
        .trim_end_matches(" at")
        .trim_end_matches(',');
    let date = parse_date(date_part)?;
    let t = parse_time(&time_part)?;
    Some((
        Some(date),
        t,
        name.trim().to_string(),
        text.trim().to_string(),
    ))
}

/// Parses a KakaoTalk macOS CSV export (`Date,User,Message` with quoted multiline rows).
fn kakaotalk_csv(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let mut msgs: Vec<Msg> = Vec::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut row_idx = 0usize;

    while i < n {
        let row_line = line;
        let mut fields: Vec<String> = Vec::new();
        loop {
            let mut field = String::new();
            if i < n && bytes[i] == b'"' {
                i += 1;
                while i < n {
                    if bytes[i] == b'"' {
                        if i + 1 < n && bytes[i + 1] == b'"' {
                            field.push('"');
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    } else {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        let ch = text[i..].chars().next().unwrap();
                        field.push(ch);
                        i += ch.len_utf8();
                    }
                }
                while i < n && bytes[i] != b',' && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
            } else {
                let start = i;
                while i < n && bytes[i] != b',' && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                field.push_str(&text[start..i]);
            }
            fields.push(field);
            if i < n && bytes[i] == b',' {
                i += 1;
                continue;
            }
            if i < n && bytes[i] == b'\r' {
                i += 1;
            }
            if i < n && bytes[i] == b'\n' {
                i += 1;
                line += 1;
            }
            break;
        }
        row_idx += 1;
        if row_idx == 1 {
            continue; // header `Date,User,Message`
        }
        if fields.len() < 3 {
            continue;
        }
        let raw_date = fields[0].trim();
        let user = fields[1].trim();
        let body = fields[2].trim();
        if raw_date.is_empty() || user.is_empty() {
            continue;
        }
        let at = raw_date.replace(' ', "T");
        let quote = format!("{raw_date}, {user}: {}", clip(body, 180));
        mention_push(
            &mut msgs,
            row_line,
            at,
            user.to_string(),
            body.to_string(),
            &quote,
        );
    }
    if msgs.is_empty() {
        return Err(crate::Error::Empty("kakaotalk"));
    }
    link_mentions(&mut msgs);
    let conv = file_stem(file).unwrap_or_else(|| "KakaoTalk chat".to_string());
    Ok(build(Kind::KakaoTalk, &conv, msgs, file))
}

pub(crate) fn kakaotalk(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    if is_kakao_csv(text) {
        return kakaotalk_csv(text, file);
    }
    let mut conv: Option<String> = None;
    let mut date: Option<(u32, u32, u32)> = None;
    let mut msgs: Vec<Msg> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let l = raw.trim_end_matches('\r');
        let lt = l.trim();
        let line = i as u32 + 1;
        if i < 3 && conv.is_none() {
            if let Some(n) = lt.strip_suffix("님과 카카오톡 대화") {
                conv = Some(n.trim().to_string());
                continue;
            }
            if let Some(n) = lt
                .strip_suffix("KakaoTalk Chats")
                .or_else(|| lt.strip_prefix("KakaoTalk Chats with"))
            {
                conv = Some(n.trim().trim_end_matches(':').to_string());
                continue;
            }
        }
        if lt.is_empty() || lt.starts_with("저장한 날짜") || lt.starts_with("Date Saved") {
            continue;
        }
        if let Some(d) = kakao_date_line(lt) {
            date = Some(d);
            continue;
        }
        match kakao_line(lt) {
            Some((d, (h, mi, s), name, body)) => {
                let (y, mo, dd) = d.or(date).unwrap_or((1970, 1, 1));
                let at = iso(y, mo, dd, h, mi, s);
                mention_push(&mut msgs, line, at, name, body, lt);
            }
            None => {
                // A continuation of the previous message, or a system notice.
                if let Some(m) = msgs.last_mut() {
                    if !lt.contains("님이 들어왔습니다") && !lt.contains("님이 나갔습니다")
                    {
                        m.text.push('\n');
                        m.text.push_str(lt);
                    }
                }
            }
        }
    }
    if msgs.is_empty() {
        return Err(crate::Error::Empty("kakaotalk"));
    }
    link_mentions(&mut msgs);
    let conv = conv
        .filter(|c| !c.is_empty())
        .or_else(|| file_stem(file))
        .unwrap_or_else(|| "KakaoTalk chat".to_string());
    Ok(build(Kind::KakaoTalk, &conv, msgs, file))
}

fn mention_push(msgs: &mut Vec<Msg>, line: u32, at: String, name: String, body: String, raw: &str) {
    let id = format!("L{line}");
    msgs.push(Msg {
        id,
        author: name,
        text: body,
        loc: Locator {
            line: Some(line),
            timestamp: Some(at.clone()),
            ..Locator::default()
        },
        at,
        parent: None,
        mentions: Vec::new(),
        quote: raw.to_string(),
    });
}

/// `@name` mentions of known speakers.
fn link_mentions(msgs: &mut [Msg]) {
    let mut names: Vec<String> = msgs.iter().map(|m| m.author.clone()).collect();
    names.sort();
    names.dedup();
    for m in msgs.iter_mut() {
        if !m.text.contains('@') {
            continue;
        }
        for n in &names {
            if *n != m.author && m.text.contains(&format!("@{n}")) {
                m.mentions.push(n.clone());
            }
        }
    }
}

fn file_stem(file: Option<&str>) -> Option<String> {
    let f = file?.replace('\\', "/");
    let base = f.rsplit('/').next()?;
    let stem = base.rsplit_once('.').map_or(base, |(s, _)| s);
    let stem = stem
        .strip_prefix("WhatsApp Chat with ")
        .or_else(|| stem.strip_prefix("WhatsApp Chat - "))
        .unwrap_or(stem);
    (!stem.is_empty()).then(|| stem.to_string())
}

// ---------------------------------------------------------------------------------------
// WhatsApp
// ---------------------------------------------------------------------------------------

/// `12/31/23, 9:15 PM - Name: text` or `[31/12/2023, 21:15:04] Name: text`. Returns the
/// raw date numbers, the time, the name and the text.
fn whatsapp_line(l: &str) -> Option<([u32; 3], Hms, String, String)> {
    let l = l.trim_start_matches(['\u{200e}', '\u{200f}']).trim();
    let (stamp, rest) = if let Some(r) = l.strip_prefix('[') {
        let (s, rest) = r.split_once(']')?;
        (s, rest.trim_start())
    } else {
        let (s, rest) = l.split_once(" - ")?;
        (s, rest)
    };
    let (date, time) = stamp.split_once(',').or_else(|| stamp.split_once(' '))?;
    let n = numbers(date);
    if n.len() != 3 || date.chars().any(|c| c.is_alphabetic()) {
        return None;
    }
    let t = parse_time(time)?;
    let (name, text) = rest.split_once(": ")?;
    let name = name.trim_start_matches(['\u{200e}', '~', ' ']).trim();
    if name.is_empty() || name.chars().count() > 60 {
        return None;
    }
    Some(([n[0], n[1], n[2]], t, name.to_string(), text.to_string()))
}

pub(crate) fn whatsapp(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let lines: Vec<&str> = text.lines().collect();
    // Year-first (`YYYY-MM-DD` / `YYYY. M. D.`) when the first number is a 4-digit year;
    // otherwise day-first when any first date number is above 12.
    let year_first = lines
        .iter()
        .filter_map(|l| whatsapp_line(l))
        .any(|(d, ..)| d[0] >= 1900);
    let day_first = !year_first
        && lines
            .iter()
            .filter_map(|l| whatsapp_line(l))
            .any(|(d, ..)| d[0] > 12);
    let mut msgs: Vec<Msg> = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let lt = raw.trim_end_matches('\r').trim();
        let line = i as u32 + 1;
        match whatsapp_line(lt) {
            Some((d, (h, mi, s), name, body)) => {
                let (y, mo, dd) = if year_first || d[0] >= 1900 {
                    (d[0], d[1], d[2])
                } else {
                    let (a, b, yr) = (d[0], d[1], d[2]);
                    let (mo, dd) = if day_first { (b, a) } else { (a, b) };
                    let y = if yr < 100 { 2000 + yr } else { yr };
                    (y, mo, dd)
                };
                let at = iso(y, mo, dd, h, mi, s);
                mention_push(&mut msgs, line, at, name, body, lt);
            }
            None => {
                if lt.is_empty() {
                    continue;
                }
                // Continuation lines; system notices carry a stamp but no `name: `.
                let stamp_only = lt.starts_with('[')
                    || lt
                        .split_once(" - ")
                        .is_some_and(|(s, _)| numbers(s).len() >= 5);
                if let Some(m) = msgs.last_mut().filter(|_| !stamp_only) {
                    m.text.push('\n');
                    m.text.push_str(lt);
                }
            }
        }
    }
    if msgs.is_empty() {
        return Err(crate::Error::Empty("whatsapp"));
    }
    link_mentions(&mut msgs);
    let conv = file_stem(file).unwrap_or_else(|| "WhatsApp chat".to_string());
    Ok(build(Kind::WhatsApp, &conv, msgs, file))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_times() {
        assert_eq!(
            unix_iso("1700000000.000100").unwrap(),
            "2023-11-14T22:13:20Z"
        );
        assert_eq!(parse_date("2024년 1월 5일 금요일"), Some((2024, 1, 5)));
        assert_eq!(parse_date("Friday, January 5, 2024"), Some((2024, 1, 5)));
        assert_eq!(parse_date("2024. 1. 5."), Some((2024, 1, 5)));
        assert_eq!(parse_time("오후 1:02"), Some((13, 2, None)));
        assert_eq!(parse_time("12:05 AM"), Some((0, 5, None)));
        assert_eq!(parse_time("9:15:04\u{202f}PM"), Some((21, 15, Some(4))));
    }

    #[test]
    fn sniffs_chat_text() {
        let kakao = "솔나루 님과 카카오톡 대화\n저장한 날짜 : 2024-01-05 10:00:00\n\n--------------- 2024년 1월 5일 금요일 ---------------\n[솔나루] [오전 9:15] 안녕하세요\n";
        assert_eq!(sniff_text(kakao), Some(Kind::KakaoTalk));
        let wa = "12/31/23, 9:15 PM - Ann: hi\n12/31/23, 9:16 PM - Bo: hey\n12/31/23, 9:17 PM - Ann: ok\n";
        assert_eq!(sniff_text(wa), Some(Kind::WhatsApp));
        let prose = "Alice met Bob on 12/31/23. They talked.\nThe meeting: productive.\n";
        assert_eq!(sniff_text(prose), None);
    }
}
