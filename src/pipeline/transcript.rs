//! Schema facts from a meeting transcript's cues without a model (`--offline --schema`).
//!
//! A subtitle file's speakers and utterances are read by `oa-convert`; its cue text also
//! comes as a prose part, which a model reads when there is one. Offline there is none,
//! so this reader matches the caller's schema against each cue instead:
//!
//! - speakers are `Person` mentions (the type named `Person`, or one with that synonym),
//!   both as the cue's speaker and where another cue names them;
//! - a schema type's name next to capitalized words is a mention of that type
//!   (`Project Atlas`, `Atlas project`), and the name is then found in every cue;
//! - a relation's name read as a verb phrase (`WORKS_ON` as `work on`, `works on`,
//!   `working on`, `worked on`) links the nearest mention of its source type before it
//!   (or the speaker, after `I` or `we`) to the nearest mention of its target type after.
//!
//! Every fact carries the char range of its mention or cue in the prose part, so the
//! part's locator map gives it the cue's file, line, `start_ms` and `end_ms`.

use std::collections::{BTreeMap, HashMap};

use tracing::info;

use crate::ir::{stable_entity_id, stable_relation_id, Entity, Modality, Provenance, Relation};
use crate::preprocess::{LocatedInput, Prebuilt};
use crate::schema::OntologySchema;

/// Most citations kept per fact.
const MAX_CITES: usize = 64;

/// Names of the speakers the prebuilt parts of a transcript found (`Person` entities).
pub fn speakers(parts: &[LocatedInput]) -> Vec<String> {
    let mut out: Vec<String> = parts
        .iter()
        .filter_map(|p| p.prebuilt.as_ref())
        .flat_map(|p| p.entities.iter())
        .filter(|e| e.entity_type == "Person")
        .filter_map(|e| e.properties.get("name")?.as_str().map(str::to_string))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// One mention in the whole prose text, in chars.
#[derive(Debug, Clone)]
struct Mention {
    ty: String,
    name: String,
    start: usize,
    end: usize,
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Byte offsets of `needle` in `hay`, ASCII case ignored, as a whole word.
fn find_words(hay: &str, needle: &str) -> Vec<usize> {
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    if n.is_empty() || n.len() > h.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i + n.len() <= h.len() {
        if h[i..i + n.len()].eq_ignore_ascii_case(n)
            && (i == 0 || !is_word_byte(h[i - 1]))
            && h.get(i + n.len()).is_none_or(|b| !is_word_byte(*b))
            && hay.is_char_boundary(i)
        {
            out.push(i);
            i += n.len();
        } else {
            i += 1;
        }
    }
    out
}

/// The words of a type or relation name: `WorkItem` and `work_item` are `work item`.
fn words_of(name: &str) -> String {
    let mut out = String::new();
    let mut prev_lower = false;
    for c in name.chars() {
        if c == '_' || c == '-' || c == ' ' {
            if !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
            }
            prev_lower = false;
            continue;
        }
        if c.is_uppercase() && prev_lower && !out.ends_with(' ') {
            out.push(' ');
        }
        prev_lower = c.is_lowercase();
        out.extend(c.to_lowercase());
    }
    out.trim().to_string()
}

/// The ways a relation name is said as a verb phrase: `works on`, `work on`, `working on`,
/// `worked on`.
fn verb_forms(name: &str) -> Vec<String> {
    let words = words_of(name);
    let mut it = words.splitn(2, ' ');
    let head = it.next().unwrap_or("");
    let rest = it.next().map(|r| format!(" {r}")).unwrap_or_default();
    if head.len() < 2 || !head.bytes().all(|b| b.is_ascii_alphabetic()) {
        return vec![words];
    }
    let base = if let Some(b) = head.strip_suffix("ies") {
        format!("{b}y")
    } else if head.ends_with("sses") || head.ends_with("ches") || head.ends_with("shes") {
        head[..head.len() - 2].to_string()
    } else if head.ends_with('s') && !head.ends_with("ss") {
        head[..head.len() - 1].to_string()
    } else {
        head.to_string()
    };
    let stem = base.strip_suffix('e').unwrap_or(&base).to_string();
    let mut forms = vec![
        head.to_string(),
        base.clone(),
        format!("{base}s"),
        format!("{base}es"),
        format!("{stem}ing"),
        format!("{stem}ed"),
    ];
    if let Some(y) = base.strip_suffix('y') {
        forms.push(format!("{y}ies"));
        forms.push(format!("{y}ied"));
    }
    forms.sort();
    forms.dedup();
    forms.into_iter().map(|f| format!("{f}{rest}")).collect()
}

/// The schema type a name or synonym names, ASCII case ignored.
fn schema_type<'a>(schema: &'a OntologySchema, name: &str) -> Option<&'a str> {
    schema
        .entity_types
        .iter()
        .find(|t| {
            t.name.eq_ignore_ascii_case(name)
                || t.synonyms.iter().any(|s| s.eq_ignore_ascii_case(name))
        })
        .map(|t| t.name.as_str())
}

/// A capitalized word run starting at byte `at` of `s` (`Atlas Beta`), its byte length.
fn caps_after(s: &str, at: usize) -> usize {
    let mut end = at;
    let mut pos = at;
    loop {
        let rest = &s[pos..];
        let ws = rest.len() - rest.trim_start_matches([' ', '\t']).len();
        let word_start = pos + ws;
        let word: &str = s[word_start..]
            .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '\''))
            .next()
            .unwrap_or("");
        if word.is_empty() || !word.chars().next().is_some_and(char::is_uppercase) {
            return end - at;
        }
        // Only spaces may join the words of one name.
        if pos != at && ws == 0 {
            return end - at;
        }
        end = word_start + word.len();
        pos = end;
    }
}

/// A capitalized word run that ends at byte `at` of `s` (before a type word), its start.
fn caps_before(s: &str, at: usize) -> usize {
    let mut start = at;
    let head = s[..at].trim_end_matches([' ', '\t']);
    if head.len() == at {
        return at;
    }
    let mut cut = head.len();
    loop {
        let piece = &head[..cut];
        let word_start = piece
            .rfind(|c: char| !(c.is_alphanumeric() || c == '-' || c == '\''))
            .map(|i| i + piece[i..].chars().next().map_or(1, char::len_utf8))
            .unwrap_or(0);
        let word = &piece[word_start..];
        if word.is_empty() || !word.chars().next().is_some_and(char::is_uppercase) {
            return start;
        }
        start = word_start;
        let before = piece[..word_start].trim_end_matches([' ', '\t']);
        if before.len() == word_start || before.is_empty() {
            return start;
        }
        cut = before.len();
    }
}

/// Facts the caller's schema finds in a transcript's prose part, with char ranges in it.
pub fn offline_facts(
    part: &LocatedInput,
    schema: &OntologySchema,
    speakers: &[String],
) -> Prebuilt {
    let started = std::time::Instant::now();
    let text = crate::pipeline::grounded_v5::borrow_full_text(&part.input);
    let total_chars = text.chars().count();
    // Cue spans in chars, from the part's locator map; the whole text when there is none.
    let spans: Vec<(usize, usize)> = part
        .locator
        .as_ref()
        .map(|m| m.spans.iter().map(|s| (s.0, s.1)).collect())
        .filter(|v: &Vec<_>| !v.is_empty())
        .unwrap_or_else(|| vec![(0, total_chars)]);
    // Each cue's text; spans are sorted, so one forward walk turns chars into bytes.
    let mut cues: Vec<(usize, usize, &str)> = Vec::with_capacity(spans.len());
    let (mut ci, mut bi) = (0usize, 0usize);
    let mut to_byte = |c: usize| -> usize {
        if c < ci {
            (ci, bi) = (0, 0);
        }
        for ch in text[bi..].chars() {
            if ci == c {
                break;
            }
            bi += ch.len_utf8();
            ci += 1;
        }
        bi
    };
    for &(s, e) in &spans {
        let (bs, be) = (to_byte(s), to_byte(e));
        cues.push((s, e, &text[bs..be.max(bs)]));
    }
    let person = schema_type(schema, "Person").map(str::to_string);
    // The speaker of each cue (`Name: ...`) and where its own words start, in bytes.
    let cue_speaker = |body: &str| -> Option<(String, usize)> {
        speakers
            .iter()
            .filter(|s| {
                body.len() > s.len() + 1
                    && body.starts_with(s.as_str())
                    && body[s.len()..].starts_with(':')
            })
            .max_by_key(|s| s.len())
            .map(|s| (s.clone(), s.len() + 1))
    };
    let chars_to = |body: &str, b: usize| body[..b].chars().count();

    // Pass 1: names of each type, from a type word beside capitalized words.
    let mut names: Vec<(String, String)> = Vec::new();
    if let Some(p) = &person {
        names.extend(speakers.iter().map(|s| (p.clone(), s.clone())));
    }
    for t in &schema.entity_types {
        if Some(&t.name) == person.as_ref() {
            continue;
        }
        let mut words: Vec<String> = std::iter::once(words_of(&t.name))
            .chain(t.synonyms.iter().map(|s| words_of(s)))
            .filter(|w| w.len() >= 2)
            .collect();
        words.sort();
        words.dedup();
        for (_, _, body) in &cues {
            for w in &words {
                for at in find_words(body, w) {
                    let after = caps_after(body, at + w.len());
                    let word_is_caps = body[at..].starts_with(|c: char| c.is_uppercase());
                    let span = if after > 0 && word_is_caps {
                        Some((at, at + w.len() + after))
                    } else {
                        let before = caps_before(body, at);
                        (before < at).then_some((before, at + w.len()))
                    };
                    if let Some((a, b)) = span {
                        let name = body[a..b].trim().to_string();
                        if !names.iter().any(|(ty, n)| *ty == t.name && *n == name) {
                            names.push((t.name.clone(), name));
                        }
                    }
                }
            }
        }
    }
    // Longer names first, so `Project Atlas Beta` wins over `Project Atlas`.
    names.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.cmp(b)));

    let mut entities: Vec<Entity> = Vec::new();
    let mut ent_at: HashMap<String, usize> = HashMap::new();
    let mut relations: Vec<Relation> = Vec::new();
    let mut rel_at: HashMap<String, usize> = HashMap::new();
    let prov = |s: usize, e: usize, evidence: &str| {
        let mut p = Provenance::empty(Modality::Text);
        p.char_start = Some(s);
        p.char_end = Some(e);
        p.evidence = Some(evidence.to_string());
        p.verified = Some(true);
        p
    };
    let mut add_entity = |m: &Mention, evidence: &str, entities: &mut Vec<Entity>| -> String {
        let id = stable_entity_id(&m.ty, &m.name);
        let p = prov(m.start, m.end, evidence);
        match ent_at.get(&id) {
            Some(&i) => {
                if entities[i].provenance.len() < MAX_CITES {
                    entities[i].provenance.push(p);
                }
            }
            None => {
                ent_at.insert(id.clone(), entities.len());
                let mut properties = BTreeMap::new();
                properties.insert("name".to_string(), serde_json::Value::from(m.name.clone()));
                entities.push(Entity {
                    typed_by_source: false,
                    id: id.clone(),
                    entity_type: m.ty.clone(),
                    properties,
                    aliases: Vec::new(),
                    provenance: vec![p],
                    confidence: Some(1.0),
                    lineage: None,
                    status: None,
                    retracted_reason: None,
                });
            }
        }
        id
    };
    let rels: Vec<(String, String, String, Vec<String>)> = schema
        .relation_types
        .iter()
        .filter_map(|r| {
            let s = schema_type(schema, &r.source)?.to_string();
            let t = schema_type(schema, &r.target)?.to_string();
            let mut forms = verb_forms(&r.name);
            if let Some(l) = &r.label {
                forms.push(words_of(l));
            }
            Some((r.name.clone(), s, t, forms))
        })
        .collect();

    // Pass 2: mentions and relations, cue by cue.
    for (cs, _ce, body) in &cues {
        let speaker = cue_speaker(body);
        let words_from = speaker.as_ref().map_or(0, |s| s.1);
        let spoken = &body[words_from..];
        let quote = spoken.trim();
        let mut mentions: Vec<Mention> = Vec::new();
        if let (Some(p), Some((name, _))) = (&person, &speaker) {
            let m = Mention {
                ty: p.clone(),
                name: name.clone(),
                start: *cs,
                end: cs + name.chars().count(),
            };
            add_entity(&m, quote, &mut entities);
        }
        let mut taken: Vec<(usize, usize)> = Vec::new();
        for (ty, name) in &names {
            for at in find_words(spoken, name) {
                let (a, b) = (words_from + at, words_from + at + name.len());
                if taken.iter().any(|&(x, y)| a < y && x < b) {
                    continue;
                }
                taken.push((a, b));
                let m = Mention {
                    ty: ty.clone(),
                    name: name.clone(),
                    start: cs + chars_to(body, a),
                    end: cs + chars_to(body, b),
                };
                add_entity(&m, quote, &mut entities);
                mentions.push(m);
            }
        }
        mentions.sort_by_key(|m| m.start);
        for (rname, sty, tty, forms) in &rels {
            for f in forms {
                for at in find_words(spoken, f) {
                    let v = cs + chars_to(body, words_from + at);
                    let v_end = v + f.chars().count();
                    let target = mentions.iter().find(|m| m.start >= v_end && m.ty == *tty);
                    let source = mentions
                        .iter()
                        .rev()
                        .find(|m| m.end <= v && m.ty == *sty)
                        .cloned()
                        .or_else(|| {
                            // `I work on ...`: the speaker is the subject.
                            let (name, _) = speaker.as_ref()?;
                            if person.as_deref() != Some(sty.as_str()) {
                                return None;
                            }
                            let before = spoken[..at].to_ascii_lowercase();
                            let first_person =
                                ["i", "i'm", "we", "we're", "i've", "we've", "i'll", "we'll"]
                                    .iter()
                                    .any(|p| !find_words(&before, p).is_empty());
                            first_person.then(|| Mention {
                                ty: sty.clone(),
                                name: name.clone(),
                                start: *cs,
                                end: cs + name.chars().count(),
                            })
                        });
                    let (Some(s), Some(t)) = (source, target) else {
                        continue;
                    };
                    let (sid, tid) = (
                        stable_entity_id(&s.ty, &s.name),
                        stable_entity_id(&t.ty, &t.name),
                    );
                    if sid == tid {
                        continue;
                    }
                    let id = stable_relation_id(rname, &sid, &tid);
                    let p = prov(*cs, cs + body.chars().count(), quote);
                    match rel_at.get(&id) {
                        Some(&i) => {
                            if relations[i].provenance.len() < MAX_CITES {
                                relations[i].provenance.push(p);
                            }
                        }
                        None => {
                            rel_at.insert(id.clone(), relations.len());
                            relations.push(Relation {
                                roles: Default::default(),
                                id,
                                relation_type: rname.clone(),
                                source_id: sid,
                                target_id: tid,
                                properties: BTreeMap::new(),
                                provenance: vec![p],
                                confidence: Some(1.0),
                                lineage: None,
                                status: None,
                                retracted_reason: None,
                            });
                        }
                    }
                }
            }
        }
    }
    info!(
        cues = cues.len(),
        speakers = speakers.len(),
        names = names.len(),
        entities = entities.len(),
        relations = relations.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "offline transcript facts read with the schema"
    );
    Prebuilt {
        entities,
        relations,
        ..Prebuilt::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verb_forms_of_relation_names() {
        let f = verb_forms("WORKS_ON");
        for w in ["works on", "work on", "working on", "worked on"] {
            assert!(f.contains(&w.to_string()), "{w} in {f:?}");
        }
        assert!(verb_forms("MANAGES").contains(&"managing".to_string()));
        assert!(verb_forms("STUDIES").contains(&"study".to_string()));
        assert_eq!(words_of("WorkItem"), "work item");
    }

    #[test]
    fn capitalized_runs_beside_a_type_word() {
        let s = "we start Project Atlas Beta today";
        let at = s.find("Project").unwrap() + "Project".len();
        assert_eq!(&s[at..at + caps_after(s, at)], " Atlas Beta");
        let s = "the Atlas project is late";
        let at = s.find("project").unwrap();
        assert_eq!(&s[caps_before(s, at)..at], "Atlas ");
        assert_eq!(find_words("Atlas, atlas! atlases", "atlas"), vec![0, 7]);
    }
}
