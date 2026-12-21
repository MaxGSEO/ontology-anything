//! A tiny event walker over `quick-xml`, so the format readers deal with local names,
//! attributes and decoded text only.

use quick_xml::events::Event;
use quick_xml::Reader;

pub(crate) enum Ev {
    /// `attrs` keep their qualified names (`r:id`); [`Ev::attr`] also matches by local name.
    Start {
        name: String,
        attrs: Vec<(String, String)>,
    },
    End {
        name: String,
    },
    Text(String),
}

impl Ev {
    pub(crate) fn attr(&self, key: &str) -> Option<&str> {
        match self {
            Ev::Start { attrs, .. } => attrs
                .iter()
                .find(|(k, _)| k == key)
                .or_else(|| {
                    attrs
                        .iter()
                        .find(|(k, _)| k.rsplit(':').next() == Some(key) && !key.contains(':'))
                })
                .map(|(_, v)| v.as_str()),
            _ => None,
        }
    }
}

fn local(qname: &[u8]) -> String {
    let n = match qname.iter().rposition(|&b| b == b':') {
        Some(i) => &qname[i + 1..],
        None => qname,
    };
    String::from_utf8_lossy(n).into_owned()
}

/// Walks every element and text node. Empty elements are reported as start + end.
/// Stops at the first syntax error and returns it.
pub(crate) fn walk(xml: &str, mut f: impl FnMut(Ev)) -> Result<(), String> {
    walk_at(xml, |ev, _| f(ev))
}

/// [`walk`] that also passes the byte offset where each event starts.
pub(crate) fn walk_at(xml: &str, mut f: impl FnMut(Ev, usize)) -> Result<(), String> {
    let mut reader = Reader::from_str(xml);
    {
        let cfg = reader.config_mut();
        cfg.trim_text(false);
        cfg.check_end_names = false;
        cfg.expand_empty_elements = true;
    }
    loop {
        let pos = reader.buffer_position() as usize;
        let mut f = |ev: Ev| f(ev, pos);
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let attrs = e
                    .attributes()
                    .flatten()
                    .map(|a| {
                        let v = a
                            .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                            .map(|v| v.into_owned())
                            .unwrap_or_else(|_| String::from_utf8_lossy(&a.value).into_owned());
                        (String::from_utf8_lossy(a.key.as_ref()).into_owned(), v)
                    })
                    .collect();
                f(Ev::Start {
                    name: local(e.name().as_ref()),
                    attrs,
                });
            }
            Ok(Event::End(e)) => f(Ev::End {
                name: local(e.name().as_ref()),
            }),
            Ok(Event::Text(t)) => {
                let s = t.decode().map(|c| c.into_owned()).unwrap_or_default();
                if !s.is_empty() {
                    f(Ev::Text(s));
                }
            }
            Ok(Event::CData(t)) => f(Ev::Text(String::from_utf8_lossy(&t).into_owned())),
            Ok(Event::GeneralRef(r)) => {
                let resolved = match r.resolve_char_ref() {
                    Ok(Some(c)) => Some(c.to_string()),
                    _ => {
                        let name = String::from_utf8_lossy(&r).into_owned();
                        quick_xml::escape::resolve_predefined_entity(&name)
                            .map(str::to_string)
                            .or_else(|| crate::html::named_entity(&name).map(|c| c.to_string()))
                    }
                };
                if let Some(s) = resolved {
                    f(Ev::Text(s));
                }
            }
            Ok(Event::Eof) => return Ok(()),
            Ok(_) => {}
            Err(e) => {
                return Err(format!(
                    "XML error at byte {}: {e}",
                    reader.error_position()
                ))
            }
        }
    }
}
