//! ZIP archives and structured inputs (source code, notebooks, chat exports, calendars,
//! contacts, GeoJSON, GPX). An archive's files are read one by one through the normal
//! input path; structured inputs become parts that already carry their facts, so no
//! strategy and no model runs for them.

use std::collections::HashSet;

use tracing::{info, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::{stable_entity_id, stable_relation_id, Entity, Modality, Provenance, Relation};
use crate::preprocess::document::{to_doc, TextPart};
use crate::preprocess::{LocatedInput, Prebuilt, PreprocessedInput};

pub const ZIP_MIME: &str = "application/zip";
pub const TAR_MIME: &str = "application/x-tar";
pub const TAR_GZ_MIME: &str = "application/gzip";
pub const SQLITE_MIME: &str = oa_convert::sqlite::SQLITE_MIME;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveKind {
    Zip,
    Tar,
    TarGz,
}

impl ArchiveKind {
    fn label(self) -> &'static str {
        match self {
            ArchiveKind::Zip => "zip",
            ArchiveKind::Tar => "tar",
            ArchiveKind::TarGz => "tar.gz",
        }
    }
}

pub fn is_archive_mime(mime: &str) -> bool {
    matches!(mime, ZIP_MIME | TAR_MIME | TAR_GZ_MIME)
}

/// The codec of a detected single compressed stream (gzip that is not a `.tar.gz`, zstd,
/// bzip2, xz). Only the MIME types detection reports count, not upload aliases.
pub fn compressed_codec(mime: &str) -> Option<oa_convert::compressed::Codec> {
    oa_convert::compressed::Codec::ALL
        .into_iter()
        .find(|c| c.mime() == mime)
}

/// Where the reader is in a tree of nested archives, and what is left of its limits.
pub struct Walk {
    pub limits: oa_convert::archive::ZipLimits,
    pub budget: oa_convert::archive::Budget,
    pub depth: usize,
}

impl Walk {
    pub fn new() -> Self {
        Self::with_limits(oa_convert::archive::ZipLimits::default())
    }

    pub fn with_limits(limits: oa_convert::archive::ZipLimits) -> Self {
        Walk {
            budget: oa_convert::archive::Budget::new(&limits),
            limits,
            depth: 0,
        }
    }
}

impl Default for Walk {
    fn default() -> Self {
        Self::new()
    }
}

/// Reads a ZIP archive under the default limits; see [`preprocess_archive`].
pub fn preprocess_zip_with(
    data: &[u8],
    limits: oa_convert::archive::ZipLimits,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    let mut walk = Walk::with_limits(limits);
    preprocess_archive(data, ArchiveKind::Zip, None, cfg, &mut walk)
}

/// Reads a SQLite 3 database directly into prebuilt entities and foreign-key relations.
pub fn preprocess_sqlite(data: &[u8], file: Option<&str>) -> Result<Vec<LocatedInput>> {
    let file = file.filter(|f| !f.is_empty());
    let g = oa_convert::sqlite::extract(data, file)
        .map_err(|e| EngineError::InvalidMedia(format!("cannot read sqlite: {e}")))?;
    let prebuilt = prebuilt_from(&g);
    info!(
        file = file.unwrap_or(""),
        entities = prebuilt.entities.len(),
        relations = prebuilt.relations.len(),
        "sqlite database read without a model"
    );
    let mut part = LocatedInput::new(
        PreprocessedInput {
            columns: None,
            table_name: None,
            modality: Modality::Text,
            detected_mime: SQLITE_MIME.to_string(),
            duration_ms: None,
            chunks: Vec::new(),
        },
        None,
    );
    part.prebuilt = Some(prebuilt);
    part.warnings = g.warnings;
    Ok(vec![part])
}

/// Each file of a ZIP, TAR or TAR.GZ archive, read as if uploaded alone; its parts name
/// the file. Files that cannot be read are skipped with a warning on the first part.
pub fn preprocess_archive(
    data: &[u8],
    kind: ArchiveKind,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut Walk,
) -> Result<Vec<LocatedInput>> {
    let label = kind.label();
    if walk.depth >= walk.limits.max_depth {
        warn!(
            archive = label,
            depth = walk.depth,
            file = file.unwrap_or(""),
            "archive refused: nested too deep"
        );
        return Err(EngineError::InvalidMedia(format!(
            "archive nested deeper than {} levels",
            walk.limits.max_depth
        )));
    }
    let unpacked = match kind {
        ArchiveKind::Zip => oa_convert::archive::unpack(data, &walk.limits, &mut walk.budget),
        ArchiveKind::Tar => oa_convert::archive::unpack_tar(data, &walk.limits, &mut walk.budget),
        ArchiveKind::TarGz => {
            oa_convert::archive::unpack_tar_gz(data, &walk.limits, &mut walk.budget)
        }
    }
    .map_err(|e| {
        match oa_convert::archive::cut_short(data).filter(|_| kind == ArchiveKind::Zip) {
            // Cut short before one complete file: the cut is the cause.
            Some(d) => EngineError::InvalidMedia(if cfg.reject_damaged {
                d.refused(file.unwrap_or(label))
            } else {
                d.nothing_left(file.unwrap_or(label))
            }),
            None => EngineError::InvalidMedia(format!("cannot read {label}: {e}")),
        }
    })?;
    let name = file.unwrap_or(label);
    let note = match &unpacked.damage {
        Some(d) if cfg.reject_damaged => {
            warn!(archive = label, file = name, cause = %d.cause(), at = d.at, "damaged archive refused (reject_damaged)");
            return Err(EngineError::InvalidMedia(d.refused(name)));
        }
        Some(d) => {
            let w = d.warning(name);
            warn!(archive = label, file = name, "{w}");
            Some(w)
        }
        None => None,
    };
    let entries = unpacked.entries.into_iter().map(|e| (e.path, e.data));
    let res = parts_of_entries(entries, unpacked.skipped, label, file, cfg, walk);
    match (res, note) {
        // Entries read before the cut are whole: a note, so the result is not partial.
        (Ok(mut parts), Some(w)) => {
            parts[0].notes.insert(0, w);
            Ok(parts)
        }
        (Err(EngineError::InvalidMedia(m)), Some(w)) => {
            Err(EngineError::InvalidMedia(format!("{m} ({w})")))
        }
        (res, _) => res,
    }
}

/// Files read as one input, the way an archive's entries are: each file through the
/// normal input path with its relative `path` as the `file` of its facts, so tables
/// from different files are read together and joined by their foreign keys. A folder
/// passed with `--merge` reads its table files this way (no archive limits apply: the
/// caller caps how much it bundles).
pub fn preprocess_files<B: AsRef<[u8]>>(
    files: Vec<(String, B)>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    let mut walk = Walk::new();
    parts_of_entries(files, Vec::new(), "folder", None, cfg, &mut walk)
}

/// Reads the entries of an archive (or a bundle of files) one by one; see
/// [`preprocess_archive`]. `skipped` holds notes on entries that were not read.
fn parts_of_entries<B: AsRef<[u8]>>(
    entries: impl IntoIterator<Item = (String, B)>,
    skipped: Vec<String>,
    label: &str,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut Walk,
) -> Result<Vec<LocatedInput>> {
    let mut warnings = skipped;
    let mut parts: Vec<LocatedInput> = Vec::new();
    // Obsidian notes are read together, so their links resolve across the vault.
    let mut entries: Vec<(String, B)> = entries.into_iter().collect();
    let outer = file.filter(|_| walk.depth >= 1);
    if let Some(vault) = super::obsidian::take_vault(&mut entries, outer, cfg.aom_note_names) {
        parts.push(vault);
    }
    // A Shapefile's .shp, .shx, .dbf, .prj and .cpg are one layer, read together.
    for mut p in super::datafile::take_layers(&mut entries, cfg, &mut warnings) {
        warnings.append(&mut p.warnings);
        parts.push(p);
    }
    // Neo4j CSV files are read together, so relationships link nodes of other files.
    match super::graph::take_neo4j(&mut entries) {
        Some(Ok(graph)) => parts.push(graph),
        Some(Err(e)) => {
            warn!(archive = label, error = %e, "neo4j csv files not read");
            warnings.push(format!("{label}: {e}"));
        }
        None => {}
    }
    walk.depth += 1;
    for (entry_path, data) in entries {
        // Inside a nested archive, paths start with the archive's own path.
        let path = match file.filter(|_| walk.depth > 1) {
            Some(outer) => format!("{outer}/{entry_path}"),
            None => entry_path.clone(),
        };
        let ct = crate::cli::content_type_for(std::path::Path::new(&entry_path));
        match super::parts_at(data.as_ref(), ct, Some(&path), cfg, walk) {
            Ok(inner) => {
                for mut p in inner {
                    if p.file.is_none() {
                        p.file = Some(path.clone());
                    }
                    warnings.append(&mut p.warnings);
                    parts.push(p);
                }
            }
            Err(e) => {
                warn!(archive = label, entry = %path, error = %e, "archive entry skipped");
                warnings.push(format!("{label} entry {path} skipped: {e}"));
            }
        }
    }
    walk.depth -= 1;
    info!(
        archive = label,
        file = file.unwrap_or(""),
        parts = parts.len(),
        warnings = warnings.len(),
        depth = walk.depth,
        "archive preprocessed"
    );
    if parts.is_empty() {
        let why = warnings.first().cloned().unwrap_or_default();
        return Err(EngineError::InvalidMedia(format!(
            "{label} has no readable files{}",
            if why.is_empty() {
                String::new()
            } else {
                format!(" ({why})")
            }
        )));
    }
    // Archive-wide warnings travel on the first part only.
    parts[0].warnings = warnings;
    // Titles name files; the archive as a whole has none.
    for p in &mut parts {
        p.title = None;
    }
    Ok(parts)
}

/// One compressed file (`t.csv.gz`, `a.jsonl.zst`): decompressed under the archive limits
/// and read through the normal input path as the file inside it, named by the outer name
/// without its compression extension, else by the gzip header's stored name, else known
/// by its magic bytes. Facts keep the offsets and lines of the decompressed text, so they
/// match the uncompressed file read directly. Nested compression counts against
/// `walk.limits.max_depth`.
pub fn preprocess_compressed(
    data: &[u8],
    codec: oa_convert::compressed::Codec,
    claimed: Option<&str>,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut Walk,
) -> Result<Vec<LocatedInput>> {
    let label = codec.label();
    if walk.depth >= walk.limits.max_depth {
        warn!(
            codec = label,
            depth = walk.depth,
            file = file.unwrap_or(""),
            "compressed stream refused: nested too deep"
        );
        return Err(EngineError::InvalidMedia(format!(
            "{label} stream nested deeper than {} levels",
            walk.limits.max_depth
        )));
    }
    let mut unpacked = oa_convert::compressed::decompress(data, &walk.limits, &mut walk.budget)
        .map_err(|e| EngineError::InvalidMedia(format!("cannot read {label}: {e}")))?;
    let name = file.unwrap_or(label);
    // A stream cut short: refused when asked, else its complete records only.
    let mut damage = unpacked.damage(data.len());
    if let Some(d) = damage.as_mut() {
        if cfg.reject_damaged {
            warn!(
                codec = label,
                file = name,
                at = d.at,
                "truncated stream refused (reject_damaged)"
            );
            return Err(EngineError::InvalidMedia(d.refused(name)));
        }
        let inner_name = file
            .and_then(oa_convert::compressed::inner_name)
            .or(unpacked.stored_name.as_deref());
        let before = unpacked.data.len();
        unpacked.data = complete_records(std::mem::take(&mut unpacked.data), inner_name);
        d.dropped_tail = before.saturating_sub(unpacked.data.len()) as u64;
        if unpacked.data.iter().all(u8::is_ascii_whitespace) {
            warn!(
                codec = label,
                file = name,
                at = d.at,
                "truncated stream holds no complete record"
            );
            return Err(EngineError::InvalidMedia(d.nothing_left(name)));
        }
    }
    let inner: Option<String> = file
        .and_then(oa_convert::compressed::inner_name)
        .map(str::to_string)
        .or(unpacked.stored_name.clone());
    // The inner file's extension names its type; with none, a claimed type that is not
    // the compression itself (`text/csv` sent for a `.gz`) still helps, and otherwise the
    // bytes speak for themselves.
    let inner_ct = file
        .and_then(|f| crate::cli::inner_content_type(std::path::Path::new(f)))
        .or_else(|| {
            unpacked
                .stored_name
                .as_deref()
                .and_then(|n| crate::cli::content_type_for(std::path::Path::new(n)))
        })
        .or_else(|| {
            claimed.filter(|c| {
                oa_convert::compressed::Codec::from_mime(c).is_none()
                    && !c
                        .trim()
                        .to_ascii_lowercase()
                        .starts_with("application/octet-stream")
            })
        });
    info!(
        codec = label,
        file = file.unwrap_or(""),
        inner = inner.as_deref().unwrap_or(""),
        inner_type = inner_ct.unwrap_or("auto"),
        packed = data.len(),
        bytes = unpacked.data.len(),
        "decompressed from {label} ({} bytes -> {} bytes)",
        data.len(),
        unpacked.data.len()
    );
    walk.depth += 1;
    let res = super::parts_at(
        &unpacked.data,
        inner_ct,
        inner.as_deref().or(file),
        cfg,
        walk,
    );
    walk.depth -= 1;
    let mut parts = res?;
    if let (Some(d), Some(first)) = (damage, parts.first_mut()) {
        let w = d.warning(name);
        warn!(codec = label, file = name, "{w}");
        // A note, not a warning: the rows kept are whole, so the result is not partial.
        first.notes.insert(0, w);
    }
    Ok(parts)
}

/// The complete records of a decompressed text cut short: up to its last complete line,
/// row, JSON element or XML element, with the containers the cut left open closed. A
/// binary inner file (a ZIP package, a PDF) is kept whole: its own reader recovers what
/// it can.
pub(crate) fn complete_records(mut data: Vec<u8>, inner_name: Option<&str>) -> Vec<u8> {
    use oa_convert::damage::{complete_prefix, Records};
    if oa_convert::archive::is_zip(&data) || oa_convert::damage::is_binary(&data) {
        return data;
    }
    let ct = inner_name.and_then(|n| crate::cli::content_type_for(std::path::Path::new(n)));
    let kind = Records::of(inner_name, ct, &data);
    let rebuilt = match complete_prefix(&data, kind) {
        std::borrow::Cow::Borrowed(b) => Err(b.len()),
        std::borrow::Cow::Owned(o) => Ok(o),
    };
    match rebuilt {
        Err(len) => {
            data.truncate(len);
            data
        }
        Ok(o) => o,
    }
}

pub fn preprocess_zip(
    data: &[u8],
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut Walk,
) -> Result<Vec<LocatedInput>> {
    preprocess_archive(data, ArchiveKind::Zip, file, cfg, walk)
}

/// A structured input: one part holding its facts, plus a text part for its prose
/// (notebook Markdown cells), which a strategy reads as usual.
pub fn preprocess_structured(
    text: &str,
    kind: oa_convert::Kind,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    let file = file.filter(|f| !f.is_empty());
    let out = oa_convert::structured::extract(text, kind, file)
        .map_err(|e| EngineError::InvalidMedia(format!("cannot read {}: {e}", kind.name())))?;
    let mut parts = Vec::new();
    if !out.graph.is_empty() {
        let mut prebuilt = prebuilt_from(&out.graph);
        prebuilt.schema = partitioned_schema(&out.graph, &prebuilt);
        info!(
            kind = kind.name(),
            file = file.unwrap_or(""),
            entities = prebuilt.entities.len(),
            relations = prebuilt.relations.len(),
            "structured facts read without a model"
        );
        let mut part = LocatedInput::new(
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
        part.prebuilt = Some(prebuilt);
        part.warnings = out.graph.warnings.clone();
        part.notes = out.graph.notes.clone();
        parts.push(part);
    }
    if !out.prose.is_empty() {
        let mut tp = TextPart::new("text/markdown", "\n\n");
        for seg in &out.prose {
            if let Some(t) = seg.as_text() {
                tp.push(t, to_doc(&seg.locator));
            }
        }
        if !tp.is_empty() {
            let mut prose = tp.finish(cfg)?;
            prose.restates_prebuilt = kind == oa_convert::Kind::Subtitle && !parts.is_empty();
            parts.push(prose);
        }
    }
    if let Some(first) = parts.first_mut() {
        first.title = out.title;
    }
    Ok(parts)
}

/// When a `Table` node of a SQL dump states `partition_key` (auto-ontology-mcp AOM-243),
/// the schema of the facts' types in order of first use, the type of that table's rows
/// carrying the key. `None` when no table is partitioned: the types are then listed as
/// for any other deterministic result.
fn partitioned_schema(
    g: &oa_convert::Graph,
    prebuilt: &Prebuilt,
) -> Option<crate::schema::OntologySchema> {
    let keys: std::collections::HashMap<&str, Vec<String>> = g
        .nodes
        .iter()
        .filter(|n| n.kind == "Table")
        .filter_map(|n| {
            let parts: Vec<String> = n
                .props
                .get("partition_key")?
                .as_array()?
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            (!parts.is_empty()).then_some((n.name.as_str(), parts))
        })
        .collect();
    if keys.is_empty() {
        return None;
    }
    let mut by_type: std::collections::HashMap<&str, &Vec<String>> =
        std::collections::HashMap::new();
    for n in g.nodes.iter().filter(|n| n.kind != "Table") {
        if let Some(k) = n
            .props
            .get("table")
            .and_then(|t| t.as_str())
            .and_then(|t| keys.get(t))
        {
            by_type.entry(n.kind.as_str()).or_insert(k);
        }
    }
    let mut schema = crate::schema::OntologySchema::default();
    let mut seen: HashSet<&str> = HashSet::new();
    for e in &prebuilt.entities {
        let ty = e.entity_type.as_str();
        if seen.insert(ty) {
            let mut def = crate::pipeline::deterministic::entity_def(ty);
            def.partition_key = by_type.get(ty).map(|k| (*k).clone()).unwrap_or_default();
            schema.entity_types.push(def);
        }
    }
    info!(
        partitioned = by_type.len(),
        "partition keys of SQL tables kept on their entity types"
    );
    Some(schema)
}

/// Graph nodes and edges as entities and relations with stable ids.
pub fn prebuilt_from(g: &oa_convert::Graph) -> Prebuilt {
    let prov = |cites: &[oa_convert::Cite]| -> Vec<Provenance> {
        cites
            .iter()
            .map(|c| {
                let mut p = Provenance::empty(Modality::Text);
                p.evidence = (!c.quote.is_empty()).then(|| c.quote.clone());
                p.verified = Some(true);
                p.set_doc(to_doc(&c.at));
                p
            })
            .collect()
    };
    let mut ids: std::collections::HashMap<&str, String> = std::collections::HashMap::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut entities = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let mut id = stable_entity_id(&n.kind, &n.name);
        if !used.insert(id.clone()) {
            // Two different things with one name (two features called `Park`).
            id = stable_entity_id(&n.kind, &format!("{}\u{0}{}", n.name, n.key));
            used.insert(id.clone());
        }
        ids.insert(n.key.as_str(), id.clone());
        let mut properties = std::collections::BTreeMap::new();
        properties.insert("name".to_string(), serde_json::Value::from(n.name.clone()));
        for (k, v) in &n.props {
            properties.entry(k.clone()).or_insert_with(|| v.clone());
        }
        entities.push(Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            entity_type: n.kind.clone(),
            properties,
            aliases: Vec::new(),
            provenance: prov(&n.cites),
            confidence: Some(1.0),
        });
    }
    let relations = g
        .edges
        .iter()
        .filter_map(|e| {
            let (s, t) = (ids.get(e.from.as_str())?, ids.get(e.to.as_str())?);
            Some(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: stable_relation_id(&e.kind, s, t),
                relation_type: e.kind.clone(),
                source_id: s.clone(),
                target_id: t.clone(),
                properties: e.props.clone(),
                provenance: prov(&e.cites),
                confidence: Some(1.0),
            })
        })
        .collect();
    Prebuilt {
        entities,
        relations,
        ..Prebuilt::default()
    }
}
