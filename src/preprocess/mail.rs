//! E-mail (`.eml`, Outlook `.msg`, mbox): one part with the message graph read without
//! a model (`Person`, `Email`, `SENT`, `SENT_TO`, `CC`, `REPLIES_TO`, `HAS_ATTACHMENT`),
//! a text part with the headers and body for a model (single messages only; offline it
//! is skipped like the prose files of a ZIP), and every attachment read as if uploaded
//! alone, like a ZIP entry under the same [`Walk`] limits. An attachment's parts name
//! the file `<mail file>/<attachment name>`, and the facts part lists each file with its
//! `Document` node, so the facts read from it join the message they came with.

use tracing::{info, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::Modality;
use crate::preprocess::structured::{prebuilt_from, Walk};
use crate::preprocess::{document, LocatedInput, PreprocessedInput};

/// The kind of mail file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MailKind {
    Eml,
    Msg,
    Mbox,
}

impl MailKind {
    fn label(self) -> &'static str {
        match self {
            MailKind::Eml => "eml",
            MailKind::Msg => "msg",
            MailKind::Mbox => "mbox",
        }
    }

    fn mime(self) -> &'static str {
        match self {
            MailKind::Eml => oa_convert::Format::Eml.mime(),
            MailKind::Msg => oa_convert::Format::Msg.mime(),
            MailKind::Mbox => oa_convert::Kind::Mbox.mime(),
        }
    }
}

/// The claimed type of an attachment: its file extension's, else the MIME type the
/// message declared, unless that says nothing (`application/octet-stream`).
fn attachment_type<'a>(name: &str, mime: &'a str) -> Option<&'a str> {
    crate::cli::content_type_for(std::path::Path::new(name)).or_else(|| {
        let m = mime.trim();
        (!m.is_empty() && !m.eq_ignore_ascii_case("application/octet-stream")).then_some(m)
    })
}

pub fn preprocess_mail(
    data: &[u8],
    kind: MailKind,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut Walk,
) -> Result<Vec<LocatedInput>> {
    let label = kind.label();
    let file = file.filter(|f| !f.is_empty());
    if walk.depth >= walk.limits.max_depth {
        warn!(
            format = label,
            depth = walk.depth,
            file = file.unwrap_or(""),
            "mail refused: nested too deep"
        );
        return Err(EngineError::InvalidMedia(format!(
            "message nested deeper than {} levels",
            walk.limits.max_depth
        )));
    }
    let mail = match kind {
        MailKind::Eml => oa_convert::mail::eml(data),
        MailKind::Msg => oa_convert::mail::msg(data),
        MailKind::Mbox => {
            let text = crate::preprocess::text::decode_text(data, Some(kind.mime()))
                .ok_or_else(|| EngineError::InvalidMedia("mbox is not readable text".into()))?;
            oa_convert::mail::mbox(&text)
        }
    }
    .map_err(|e| EngineError::InvalidMedia(format!("cannot read {label}: {e}")))?;
    let oa_convert::mail::MailGraph {
        mut graph,
        attachments,
        title,
    } = mail;
    if let Some(f) = file {
        graph.set_file(f);
    }

    let prebuilt = prebuilt_from(&graph);
    // Entities follow the graph's nodes one for one.
    let doc_id = |node: &str| -> Option<String> {
        let i = graph.nodes.iter().position(|n| n.key == node)?;
        prebuilt.entities.get(i).map(|e| e.id.clone())
    };
    let doc_ids: Vec<Option<String>> = attachments.iter().map(|a| doc_id(&a.node)).collect();
    let mut warnings = std::mem::take(&mut graph.warnings);
    info!(
        format = label,
        file = file.unwrap_or(""),
        entities = prebuilt.entities.len(),
        relations = prebuilt.relations.len(),
        attachments = attachments.len(),
        "mail facts read without a model"
    );
    let mut head = LocatedInput::new(
        PreprocessedInput {
            columns: None,
            table_name: None,
            modality: Modality::Text,
            detected_mime: kind.mime().to_string(),
            duration_ms: None,
            chunks: Vec::new(),
        },
        None,
    );
    head.prebuilt = Some(prebuilt);

    // The headers and body for a model, first so its reading leads; the facts above
    // stand without it.
    let mut parts: Vec<LocatedInput> = Vec::new();
    let format = match kind {
        MailKind::Eml => Some(oa_convert::Format::Eml),
        MailKind::Msg => Some(oa_convert::Format::Msg),
        MailKind::Mbox => None,
    };
    if let Some(format) = format {
        match document::preprocess_document(data, format, file, cfg) {
            Ok(text) => parts.extend(text),
            Err(e) => {
                warn!(format = label, error = %e, "mail body not read");
                warnings.push(format!("{label} body not read: {e}"));
            }
        }
    }
    parts.push(head);

    let base = file.unwrap_or(match kind {
        MailKind::Mbox => "mailbox",
        _ => "message",
    });
    let mut links: Vec<(String, String)> = Vec::new();
    walk.depth += 1;
    for (a, doc) in attachments.into_iter().zip(doc_ids) {
        let path = format!("{base}/{}", a.name);
        let Some(bytes) = a.data else {
            // The reason is already among the graph's warnings.
            info!(attachment = %a.name, bytes = 0, result = "not decoded", "attachment skipped");
            continue;
        };
        let n = bytes.len() as u64;
        if n > walk.limits.max_entry_bytes || n > walk.budget.bytes_left {
            warn!(attachment = %path, bytes = n, result = "too large", "attachment skipped");
            warnings.push(format!(
                "attachment {path} skipped: {n} bytes is over the size limit"
            ));
            continue;
        }
        if walk.budget.entries_left == 0 {
            warn!(attachment = %path, bytes = n, result = "too many files", "attachment skipped");
            warnings.push(format!(
                "attachment {path} skipped: more than {} files in this input",
                walk.limits.max_entries
            ));
            continue;
        }
        walk.budget.bytes_left -= n;
        walk.budget.entries_left -= 1;
        let ct = attachment_type(&a.name, &a.mime);
        match super::parts_at(&bytes, ct, Some(&path), cfg, walk) {
            Ok(inner) => {
                info!(
                    attachment = %path,
                    bytes = n,
                    parts = inner.len(),
                    result = "read",
                    "attachment read"
                );
                if let Some(id) = doc {
                    links.push((path.clone(), id));
                }
                for mut p in inner {
                    if p.file.is_none() {
                        p.file = Some(path.clone());
                    }
                    warnings.append(&mut p.warnings);
                    parts.push(p);
                }
            }
            Err(e) => {
                warn!(attachment = %path, bytes = n, error = %e, result = "unreadable", "attachment skipped");
                warnings.push(format!("attachment {path} skipped: {e}"));
            }
        }
    }
    walk.depth -= 1;
    info!(
        format = label,
        file = file.unwrap_or(""),
        parts = parts.len(),
        warnings = warnings.len(),
        depth = walk.depth,
        "mail preprocessed"
    );
    // Mail-wide warnings travel on the facts part, which is always kept; the title
    // names the message.
    if let Some(head) = parts.iter_mut().find(|p| p.prebuilt.is_some()) {
        head.warnings = warnings;
        head.attachments = links;
    }
    if let Some(first) = parts.first_mut() {
        first.title = title;
    }
    Ok(parts)
}
