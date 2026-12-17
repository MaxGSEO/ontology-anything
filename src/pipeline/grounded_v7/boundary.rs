//! Korean mention-boundary aliases for `grounded_v7` (zero model calls).
//!
//! Korean text writes titles and honorifics right next to a name (`김 선수`, `태진형`,
//! `유시진 대위`) and builds organization names by stacking a place in front (`미국 연방
//! 하원`). A model may keep or drop those parts, and the source uses both forms. v7 keeps
//! the entity as the model named it and adds the other surface forms the text really
//! contains as aliases, so either spelling finds the same entity:
//!
//! * a Person name ending in a title gets the bare name (`코엔형제` -> `코엔`);
//! * a Person name followed in the text by a title gets the titled form (`김` -> `김 선수`);
//! * an Organization or Location written right after another place or organization
//!   gets the stacked form (`연방 하원` -> `미국 연방 하원`).
//!
//! Every alias is a span copied from the source text, so it never adds an unsupported name.

use crate::ir::OntologyIR;
use crate::pipeline::grounded_v7::glean::entity_name;

/// Titles, honorifics and kinship words written after a Korean person's name.
/// A longer form comes before its suffix, so `위원장` wins over `원장` and `형제` over `형`.
const TITLES: &[&str] = &[
    "위원장",
    "대변인",
    "사무총장",
    "부사장",
    "부회장",
    "대통령",
    "국회의원",
    "선수",
    "감독",
    "코치",
    "대위",
    "중위",
    "소위",
    "대령",
    "중령",
    "소령",
    "장군",
    "기자",
    "대표",
    "회장",
    "사장",
    "의원",
    "장관",
    "청장",
    "교수",
    "박사",
    "원장",
    "총장",
    "총리",
    "시장",
    "지사",
    "판사",
    "검사",
    "변호사",
    "작가",
    "배우",
    "가수",
    "형제",
    "자매",
    "부부",
    "씨",
    "님",
    "형",
    "군",
    "양",
    "옹",
];

fn is_hangul(c: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&c)
}

fn has_hangul(s: &str) -> bool {
    s.chars().any(is_hangul)
}

#[derive(Debug, Default, Clone, Copy)]
pub struct BoundaryReport {
    pub stripped: usize,
    pub titled: usize,
    pub stacked: usize,
}

/// `name` without a trailing title, when what is left is a name of its own.
pub fn strip_title(name: &str) -> Option<String> {
    let name = name.trim();
    for t in TITLES {
        if let Some(base) = name.strip_suffix(t) {
            let base = base.trim_end();
            // A one-character name only counts with a space or a multi-character title
            // (`김 선수`, `박씨`); `이형` is more likely a two-syllable name.
            let chars = base.chars().count();
            if chars == 0 || !base.chars().all(|c| is_hangul(c) || c == ' ') {
                continue;
            }
            if chars == 1 && t.chars().count() == 1 && t != &"씨" {
                continue;
            }
            return Some(base.to_string());
        }
    }
    None
}

/// Byte offsets of every occurrence of `needle` in `text` that does not start inside
/// a longer Hangul word.
fn word_starts(text: &str, needle: &str) -> Vec<usize> {
    let mut out = Vec::new();
    if needle.is_empty() {
        return out;
    }
    let mut from = 0;
    while let Some(p) = text[from..].find(needle) {
        let at = from + p;
        let before = text[..at].chars().next_back();
        if !before.map(is_hangul).unwrap_or(false) {
            out.push(at);
        }
        from = at + needle.len();
    }
    out
}

/// Particles that may follow a title (`김 선수가`, `박씨는`).
const PARTICLES: &[char] = &[
    '이', '가', '은', '는', '을', '를', '의', '도', '에', '와', '과', '로', '만', '께',
];

/// `rest` starts with title `t` that ends the word: a one-syllable title (`씨`, `형`)
/// must be followed by a non-Hangul character or a particle, so `김양식` is not `김 양`.
fn title_at(rest: &str, t: &str) -> bool {
    let Some(after) = rest.strip_prefix(t) else {
        return false;
    };
    if t.chars().count() > 1 {
        return true;
    }
    match after.chars().next() {
        None => true,
        Some(c) => !is_hangul(c) || PARTICLES.contains(&c),
    }
}

fn push_alias(aliases: &mut Vec<String>, name: &str, alias: String) -> bool {
    if alias == name || aliases.iter().any(|a| a == &alias) {
        return false;
    }
    aliases.push(alias);
    true
}

pub fn apply(ir: &mut OntologyIR, text: &str) -> BoundaryReport {
    let mut report = BoundaryReport::default();
    if !has_hangul(text) {
        return report;
    }
    let names: Vec<String> = ir.entities.iter().map(entity_name).collect();
    let places: Vec<&str> = ir
        .entities
        .iter()
        .zip(&names)
        .filter(|(e, n)| {
            (e.entity_type == "Location" || e.entity_type == "Organization") && has_hangul(n)
        })
        .map(|(_, n)| n.as_str())
        .collect();
    for (e, name) in ir.entities.iter_mut().zip(&names) {
        if !has_hangul(name) {
            continue;
        }
        if e.entity_type == "Person" {
            if let Some(base) = strip_title(name) {
                if text.contains(base.as_str()) && push_alias(&mut e.aliases, name, base) {
                    report.stripped += 1;
                }
            }
            for at in word_starts(text, name) {
                let rest = &text[at + name.len()..];
                let (gap, rest) = match rest.strip_prefix(' ') {
                    Some(r) => (" ", r),
                    None => ("", rest),
                };
                if let Some(t) = TITLES.iter().find(|t| title_at(rest, t)) {
                    if push_alias(&mut e.aliases, name, format!("{name}{gap}{t}")) {
                        report.titled += 1;
                    }
                }
            }
        } else if e.entity_type == "Location" || e.entity_type == "Organization" {
            for p in &places {
                if *p == name.as_str() {
                    continue;
                }
                let stacked = format!("{p} {name}");
                if !word_starts(text, &stacked).is_empty()
                    && push_alias(&mut e.aliases, name, stacked)
                {
                    report.stacked += 1;
                }
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_titles_but_keeps_two_syllable_names() {
        assert_eq!(strip_title("코엔형제").as_deref(), Some("코엔"));
        assert_eq!(strip_title("유시진 대위").as_deref(), Some("유시진"));
        assert_eq!(strip_title("태진형").as_deref(), Some("태진"));
        assert_eq!(strip_title("박씨").as_deref(), Some("박"));
        assert_eq!(strip_title("이형"), None);
        assert_eq!(strip_title("김연아"), None);
        assert_eq!(strip_title("Smith"), None);
    }

    #[test]
    fn finds_titled_and_stacked_forms_in_text() {
        let text = "김 선수가 골을 넣었다. 미국 연방 하원은 표결했다. 김연아도 왔다.";
        let mk = |id: &str, ty: &str, name: &str| {
            let mut properties = std::collections::BTreeMap::new();
            properties.insert("name".to_string(), serde_json::json!(name));
            crate::ir::Entity {
                typed_by_source: false,
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: id.into(),
                entity_type: ty.into(),
                properties,
                aliases: vec![],
                provenance: vec![],
                confidence: None,
            }
        };
        let mut ir: OntologyIR = serde_json::from_value(serde_json::json!({
            "meta": {"input_modality": "text", "schema_mode": "strict",
                     "extraction_strategy": "grounded_v7", "cache_hit": false,
                     "provider": "", "model_used": "", "elapsed_ms": 0},
            "schema": {}, "entities": [], "relations": []
        }))
        .unwrap();
        ir.entities = vec![
            mk("a", "Person", "김"),
            mk("b", "Location", "미국"),
            mk("c", "Organization", "연방 하원"),
        ];
        let r = apply(&mut ir, text);
        assert_eq!(ir.entities[0].aliases, vec!["김 선수".to_string()]);
        assert_eq!(ir.entities[2].aliases, vec!["미국 연방 하원".to_string()]);
        assert!(ir.entities[1].aliases.is_empty());
        assert_eq!((r.titled, r.stacked), (1, 1));
    }
}
