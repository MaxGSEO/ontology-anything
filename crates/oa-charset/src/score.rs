//! How plausible a decoded text is as writing. Mojibake breaks the rules every script
//! keeps: letters of one word share a script (`M黮ler` mixes Latin and Han), a word of
//! accented Latin letters has plain ones too (`Èâàí` has none), case does not switch
//! from lower to upper inside a word (`иВАН`), Greek words carry a tonos and end in `ς`,
//! one file keeps to one script, and the commonest characters of a language are the
//! ones its text is made of. Each broken rule costs points and each common character
//! or Cyrillic letter pair earns a little; the reading with the most points wins.

use encoding_rs::Encoding;

use crate::lists;

/// The language family whose common characters a candidate's reading is held to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lang {
    Ko,
    Ja,
    Zh,
    /// A single-byte code page: only alphabets and symbols.
    Single,
}

impl Lang {
    pub(crate) fn of(enc: &'static Encoding) -> Lang {
        if enc == encoding_rs::EUC_KR {
            Lang::Ko
        } else if enc == encoding_rs::SHIFT_JIS || enc == encoding_rs::EUC_JP {
            Lang::Ja
        } else if enc == encoding_rs::GBK || enc == encoding_rs::BIG5 {
            Lang::Zh
        } else {
            Lang::Single
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cls {
    /// Whitespace, ASCII punctuation and digits, common typographic punctuation.
    Sep,
    Ascii,
    /// A non-ASCII Latin letter.
    Latin,
    Cyrillic,
    Greek,
    Hebrew,
    Arabic,
    Thai,
    Hangul,
    Kana,
    HalfKana,
    Han,
    /// A combining diacritic (Windows-1258 writes Vietnamese tones this way).
    Mark,
    /// Any other visible character: `¤`, `×`, box drawing, modifier letters.
    Symbol,
    /// Control characters, private use, U+FFFD.
    Bad,
}

fn class(c: char) -> Cls {
    let u = c as u32;
    match u {
        0x09 | 0x0A | 0x0C | 0x0D => Cls::Sep,
        0x00..=0x1F | 0x7F..=0x9F => Cls::Bad,
        0x20..=0x7E if c.is_ascii_alphabetic() => Cls::Ascii,
        0x20..=0x7E => Cls::Sep,
        0xA0 | 0xAB | 0xAD | 0xBB => Cls::Sep,
        0xA1..=0xBF | 0xD7 | 0xF7 => Cls::Symbol,
        0xC0..=0x24F | 0x1E00..=0x1EFF => Cls::Latin,
        0x300..=0x36F => Cls::Mark,
        0x37E | 0x387 => Cls::Sep,
        0x370..=0x3FF => Cls::Greek,
        0x400..=0x52F => Cls::Cyrillic,
        0x5BE | 0x5C0 | 0x5C3 | 0x5C6 | 0x5F3 | 0x5F4 => Cls::Sep,
        0x591..=0x5F2 => Cls::Hebrew,
        0x60C | 0x61B | 0x61F | 0x660..=0x66D | 0x6D4 => Cls::Sep,
        0x600..=0x6FF => Cls::Arabic,
        0xE3F => Cls::Symbol,
        0xE5A | 0xE5B => Cls::Sep,
        0xE00..=0xE7F => Cls::Thai,
        0x2013 | 0x2014 | 0x2018..=0x201E | 0x2022 | 0x2026 => Cls::Sep,
        0x200B..=0x200F | 0x2060..=0x206F | 0xFEFF => Cls::Sep,
        0x20AC | 0x2116 | 0x203B => Cls::Sep,
        // Arrows, circled numbers, shapes and stars sit in the symbol rows of CJK code
        // pages and are common in CJK text.
        0x2190..=0x21FF | 0x2460..=0x24FF | 0x25A0..=0x25FF | 0x2600..=0x26FF => Cls::Sep,
        0x3000..=0x303F | 0xFF01..=0xFF60 | 0xFFE0..=0xFFEE => Cls::Sep,
        0x3040..=0x30FF | 0x31F0..=0x31FF => Cls::Kana,
        0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7A3 => Cls::Hangul,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x3134F => Cls::Han,
        0xFF61..=0xFF9F => Cls::HalfKana,
        0xE000..=0xF8FF | 0xFFFD | 0xF0000.. => Cls::Bad,
        _ => Cls::Symbol,
    }
}

fn is_letter(k: Cls) -> bool {
    !matches!(k, Cls::Sep | Cls::Symbol | Cls::Bad | Cls::Mark)
}

/// Scripts counted for the one-script-a-file rule (Han, kana and Hangul are one).
fn script_bit(k: Cls) -> u16 {
    match k {
        Cls::Latin => 1,
        Cls::Cyrillic => 2,
        Cls::Greek => 4,
        Cls::Hebrew => 8,
        Cls::Arabic => 16,
        Cls::Thai => 32,
        Cls::Hangul | Cls::Kana | Cls::Han => 64,
        Cls::HalfKana => 128,
        _ => 0,
    }
}

/// Points a non-ASCII character of a reading costs for its encoding's rarity, so that
/// when two readings are equally plausible the common code page wins by a margin that
/// grows with the evidence: Windows-1252 over Windows-1258 for `São`, Windows-1254
/// over Windows-1257 for Turkish.
pub(crate) fn prior(enc: &'static Encoding) -> f32 {
    if enc == encoding_rs::WINDOWS_1257
        || enc == encoding_rs::WINDOWS_1258
        || enc == encoding_rs::ISO_8859_2
    {
        0.25
    } else if enc == encoding_rs::KOI8_R || enc == encoding_rs::KOI8_U {
        // Windows-1251 writes most Cyrillic files now; KOI8 wins on evidence, not ties.
        0.2
    } else if enc == encoding_rs::WINDOWS_1250
        || enc == encoding_rs::WINDOWS_1253
        || enc == encoding_rs::WINDOWS_1254
        || enc == encoding_rs::WINDOWS_1255
        || enc == encoding_rs::WINDOWS_1256
        || enc == encoding_rs::WINDOWS_874
    {
        0.05
    } else {
        0.0
    }
}

/// Points for `text` read as `lang` from an encoding of rarity `prior`; higher is more
/// plausible.
pub(crate) fn score(text: &str, lang: Lang, prior: f32) -> f32 {
    let mut s = 0f32;
    let mut scripts = 0u16;
    let mut tok: Vec<(char, Cls)> = Vec::with_capacity(32);
    // Accented Latin letters by the languages that write them, for `latin_language`.
    let mut masks: Vec<(u32, u32)> = Vec::new();
    for c in text.chars().chain(std::iter::once(' ')) {
        let k = class(c);
        scripts |= script_bit(k);
        s += char_points(c, k, lang);
        if k == Cls::Latin {
            let m = lists::latin_languages(c);
            match masks.iter_mut().find(|(x, _)| *x == m) {
                Some((_, n)) => *n += 1,
                None => masks.push((m, 1)),
            }
        }
        if !c.is_ascii() {
            s -= prior;
        }
        if k == Cls::Sep {
            if !tok.is_empty() {
                s += token_points(&tok);
                // A symbol standing alone (`§ 3`, `‡`) is typography, not mojibake.
                if tok.iter().all(|(_, k)| *k == Cls::Symbol) {
                    s += tok.len() as f32;
                }
                tok.clear();
            }
        } else {
            tok.push((c, k));
        }
    }
    s + latin_language(&masks) - 3.0 * scripts.count_ones().saturating_sub(1) as f32
}

/// A text keeps to one language: the language that writes most of its accented Latin
/// letters earns points for each of them and loses as many for each letter it does not
/// write (`ñ` among `é á ü` explains more of the text than `ń`, which only Polish
/// writes).
fn latin_language(masks: &[(u32, u32)]) -> f32 {
    let mut votes = [0u32; 32];
    let mut total = 0u32;
    for &(m, n) in masks {
        total += n;
        for (bit, v) in votes.iter_mut().enumerate() {
            if m & (1 << bit) != 0 {
                *v += n;
            }
        }
    }
    let top = votes.iter().copied().max().unwrap_or(0);
    0.4 * (2.0 * top as f32 - total as f32)
}

fn char_points(c: char, k: Cls, lang: Lang) -> f32 {
    match k {
        Cls::Bad => -10.0,
        // KOI8's box drawing never shows up in text people type.
        Cls::Symbol if (0x2500..=0x259F).contains(&(c as u32)) => -3.0,
        Cls::Symbol => -1.5,
        Cls::HalfKana => -2.5,
        Cls::Han => match lang {
            Lang::Zh if lists::common_zh(c) => 0.5,
            Lang::Ja if lists::common_ja(c) => 0.5,
            Lang::Ko if lists::common_zh(c) => -0.5,
            _ => -1.0,
        },
        Cls::Hangul => {
            if !(0xAC00..=0xD7A3).contains(&(c as u32)) {
                -1.0
            } else if lists::common_ko(c) {
                0.5
            } else if in_ks_x_1001(c) {
                -0.7
            } else {
                -3.0
            }
        }
        Cls::Kana => {
            if lang == Lang::Ja {
                0.3
            } else {
                -1.5
            }
        }
        Cls::Cyrillic if lists::rare_cyrillic(c) => -0.5,
        // Obsolete Thai letters (`ฃ ฅ ฦ`) are rare in text, and Thai digits rarer than
        // ASCII ones.
        Cls::Thai if matches!(c as u32, 0xE03 | 0xE05 | 0xE26) => -2.0,
        Cls::Thai if (0xE50..=0xE59).contains(&(c as u32)) => -0.5,
        Cls::Greek if matches!(c, 'ΐ' | 'ΰ') => -1.0,
        Cls::Greek if matches!(c, 'ϊ' | 'ϋ' | 'Ϊ' | 'Ϋ') => -0.5,
        Cls::Latin => lists::latin_weight(c),
        _ => 0.0,
    }
}

/// One of the 2350 Hangul syllables of KS X 1001 (EUC-KR without CP949's extension).
fn in_ks_x_1001(c: char) -> bool {
    let mut buf = [0u8; 4];
    let s = c.encode_utf8(&mut buf);
    let mut out = [0u8; 8];
    let mut enc = encoding_rs::EUC_KR.new_encoder();
    let (res, _, written) = enc.encode_from_utf8_without_replacement(s, &mut out, true);
    res == encoding_rs::EncoderResult::InputEmpty
        && written == 2
        && out[0] >= 0xA1
        && out[1] >= 0xA1
}

fn family(k: Cls) -> Cls {
    match k {
        Cls::Ascii => Cls::Latin,
        Cls::Kana => Cls::Han,
        k => k,
    }
}

/// Points for one word: a run of characters between separators.
fn token_points(tok: &[(char, Cls)]) -> f32 {
    if tok.iter().all(|(_, k)| *k == Cls::Ascii) {
        return 0.0;
    }
    let mut s = 0f32;
    for w in tok.windows(2) {
        let ((a, ka), (b, kb)) = (w[0], w[1]);
        if ka == Cls::Bad || kb == Cls::Bad {
            continue;
        }
        if ka == Cls::Symbol || kb == Cls::Symbol {
            if is_letter(ka) || is_letter(kb) {
                s -= 2.0;
            }
            continue;
        }
        if kb == Cls::Mark {
            if !matches!(ka, Cls::Latin | Cls::Ascii | Cls::Mark) {
                s -= 4.0;
            }
            continue;
        }
        if ka == Cls::Mark {
            continue;
        }
        let (fa, fb) = (family(ka), family(kb));
        if fa != fb {
            s -= if matches!((fa, fb), (Cls::Han, Cls::Hangul) | (Cls::Hangul, Cls::Han)) {
                2.0
            } else {
                4.0
            };
            continue;
        }
        let bicameral = matches!(fa, Cls::Latin | Cls::Cyrillic | Cls::Greek);
        if bicameral
            && !(ka == Cls::Ascii && kb == Cls::Ascii)
            && a.is_lowercase()
            && b.is_uppercase()
        {
            s -= 3.0;
        }
    }
    if tok.first().is_some_and(|(_, k)| *k == Cls::Mark) {
        s -= 4.0;
    }
    s + latin_word(tok) + cyrillic_word(tok) + greek_word(tok) + hebrew_word(tok) + thai_word(tok)
}

/// Thai spelling: a vowel or tone mark written above or below sits on a consonant (or
/// on another such mark), and a leading vowel (`เ แ โ ใ ไ`) comes before a consonant.
fn thai_word(tok: &[(char, Cls)]) -> f32 {
    if !tok.iter().any(|(_, k)| *k == Cls::Thai) {
        return 0.0;
    }
    let consonant = |c: char| ('\u{E01}'..='\u{E2E}').contains(&c);
    let mark = |c: char| matches!(c as u32, 0xE31 | 0xE34..=0xE3A | 0xE47..=0xE4E);
    let mut s = 0f32;
    for (i, &(c, _)) in tok.iter().enumerate() {
        if mark(c) {
            let prev = i.checked_sub(1).map(|j| tok[j].0);
            if !prev.is_some_and(|p| consonant(p) || mark(p)) {
                s -= 3.0;
            }
        } else if matches!(c as u32, 0xE40..=0xE44)
            && !tok.get(i + 1).is_some_and(|n| consonant(n.0))
        {
            s -= 3.0;
        }
    }
    s
}

/// A word of accented Latin letters only (`Èâàí`), or whose accents belong to no one
/// language (`Dvoøák`: `ø` is Danish, `á` is not), is mojibake.
fn latin_word(tok: &[(char, Cls)]) -> f32 {
    let (mut latin, mut ascii, mut with_mask, mut acc) = (0usize, 0usize, 0usize, u32::MAX);
    for &(c, k) in tok {
        match k {
            Cls::Ascii => ascii += 1,
            Cls::Latin => {
                latin += 1;
                let m = lists::latin_languages(c);
                if m != 0 {
                    with_mask += 1;
                    acc &= m;
                }
            }
            _ => {}
        }
    }
    if latin == 0 {
        return 0.0;
    }
    let mut s = 0f32;
    if ascii == 0 && latin >= 2 {
        s -= 3.0 * (latin - 1) as f32;
    }
    if with_mask >= 2 && acc == 0 {
        s -= 3.0;
    }
    s
}

/// Russian and Ukrainian phonotactics: common letter pairs earn points; `й` after a
/// consonant, a word that opens with `ь`, `ъ` or `ы`, and four consonants in a row
/// cost them.
fn cyrillic_word(tok: &[(char, Cls)]) -> f32 {
    if !tok.iter().any(|(_, k)| *k == Cls::Cyrillic) {
        return 0.0;
    }
    let mut s = 0f32;
    let lower: Vec<Option<char>> = tok
        .iter()
        .map(|&(c, k)| (k == Cls::Cyrillic).then(|| c.to_lowercase().next().unwrap_or(c)))
        .collect();
    if let Some(Some(first)) = lower.first() {
        if matches!(first, 'ь' | 'ъ' | 'ы') {
            s -= 3.0;
        }
    }
    let mut run = 0usize;
    for (i, c) in lower.iter().enumerate() {
        let Some(c) = *c else {
            run = 0;
            continue;
        };
        let vowel = lists::cyrillic_vowel(c);
        if vowel || matches!(c, 'ь' | 'ъ' | 'й') {
            run = 0;
        } else {
            run += 1;
            if run == 4 {
                s -= 2.0;
            }
        }
        if i == 0 {
            continue;
        }
        let Some(p) = lower[i - 1] else { continue };
        if lists::common_cyrillic_pair(p, c) {
            s += 0.5;
        }
        let p_vowel = lists::cyrillic_vowel(p);
        if c == 'й' && !p_vowel {
            s -= 2.0;
        }
        if matches!(c, 'ь' | 'ъ') && p_vowel {
            s -= 2.0;
        }
        if c == 'ы' && p_vowel {
            s -= 1.5;
        }
    }
    s
}

/// Modern Greek words of three letters or more carry a tonos, and `ς` ends a word.
fn greek_word(tok: &[(char, Cls)]) -> f32 {
    let greek: Vec<char> = tok
        .iter()
        .filter(|(_, k)| *k == Cls::Greek)
        .map(|(c, _)| *c)
        .collect();
    if greek.is_empty() {
        return 0.0;
    }
    let mut s = 0f32;
    let accented = greek.iter().any(|c| {
        matches!(
            c,
            'ά' | 'έ' | 'ή' | 'ί' | 'ό' | 'ύ' | 'ώ' | 'ΐ' | 'ΰ' | 'ϊ' | 'ϋ'
        )
    });
    if greek.len() >= 3 && !accented && greek.iter().all(|c| c.is_lowercase()) {
        s -= 1.5;
    }
    let last = greek.len() - 1;
    for w in greek.windows(2) {
        if lists::common_greek_pair(w[0], w[1]) {
            s += 0.5;
        }
    }
    for (i, c) in greek.iter().enumerate() {
        if *c == 'ς' && i != last {
            s -= 3.0;
        }
        if *c == 'σ' && i == last && last > 0 {
            s -= 1.5;
        }
    }
    s
}

/// Hebrew final letters (`ך ם ן ף ץ`) end a word, a point sits on a letter, and the
/// shin and sin dots sit on `ש` only.
fn hebrew_word(tok: &[(char, Cls)]) -> f32 {
    let mut s = 0f32;
    let point = |c: char| ('\u{5B0}'..='\u{5C7}').contains(&c);
    if tok.first().is_some_and(|(c, _)| point(*c)) {
        s -= 3.0;
    }
    for w in tok.windows(2) {
        let (a, b) = (w[0].0, w[1].0);
        if matches!(a, 'ך' | 'ם' | 'ן' | 'ף' | 'ץ') && w[1].1 == Cls::Hebrew && !point(b) {
            s -= 3.0;
        }
        if matches!(b, '\u{5C1}' | '\u{5C2}') && a != 'ש' && !point(a) {
            s -= 3.0;
        }
    }
    s
}

/// A character common in real text: printable ASCII, whitespace, Latin (with combining
/// marks, so NFD text from macOS reads), Greek, Cyrillic, Hebrew, Arabic, Indic, Thai,
/// Hangul (syllables and the conjoining jamo of NFD Hangul), kana, CJK, punctuation,
/// symbols, fullwidth forms and emoji.
pub(crate) fn is_texty(c: char) -> bool {
    matches!(c as u32,
        0x09 | 0x0a | 0x0d | 0x20..=0x7e | 0xa0..=0x52f | 0x590..=0x6ff | 0x900..=0xeff
        | 0x1100..=0x11ff | 0x1e00..=0x1fff | 0x2000..=0x2bff | 0x2e80..=0x2fdf | 0x3000..=0x33ff
        | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xa960..=0xa97f | 0xac00..=0xd7a3 | 0xd7b0..=0xd7ff
        | 0xf900..=0xfaff | 0xfe00..=0xfe0f | 0xfe30..=0xfe4f | 0xfeff | 0xff00..=0xffef
        | 0x1f000..=0x1faff | 0x20000..=0x3134f)
}
