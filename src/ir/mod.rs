use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::{info, warn};

use crate::schema::{OntologySchema, SchemaLineage, SchemaMode};

mod conflict;
pub(crate) mod identity;
pub use conflict::{conflict_hold, same_value};
pub mod known;
pub mod temporal;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::Text => "text",
            Modality::Image => "image",
            Modality::Audio => "audio",
            Modality::Video => "video",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Provenance {
    pub modality: Modality,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_end: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    /// Image region `[x, y, w, h]` that holds the evidence (OCR span), when known.
    /// Boxed: most facts have none, and 12 bytes less puts a provenance in a smaller
    /// allocation class (a table of a hundred thousand rows has as many provenances).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<Box<[u32; 4]>>,
    /// `Some(true)` when the deterministic evidence verifier matched the quote against the
    /// source; `Some(false)` when it did not; `None` for strategies that do not verify.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    /// Where the fact sits in a source document (page, slide, sheet and cells...).
    /// Empty, and absent from the JSON, for plain text and media.
    #[serde(default, flatten)]
    pub doc: DocLocator,
}

/// Location inside a converted document. Every field is optional and skipped when
/// unset, so outputs for non-document input are unchanged.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocLocator {
    /// 1-based PDF page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<u32>,
    /// 1-based PPTX slide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slide: Option<u32>,
    /// XLSX sheet name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
    /// XLSX cell range such as `A1:D20`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_range: Option<String>,
    /// 1-based DOCX paragraph (non-empty blocks only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paragraph: Option<u32>,
    /// 1-based EPUB chapter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter: Option<u32>,
    /// Heading, chapter title, `notes`, or e-mail part (`headers`, `body`, `attachments`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    /// File the fact comes from: the path inside a ZIP archive, or the name of an
    /// uploaded source file, notebook, chat export, calendar or contact file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based line in source code, a chat export, a calendar, a contact file or GPX.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based notebook cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<u32>,
    /// When the chat message was posted (ISO 8601 as the export gives it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Chat thread: the timestamp of the message replied to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread: Option<String>,
    /// JSON pointer to the record in a JSON export, such as `/features/3`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<String>,
    /// 1-based picture on a PDF page (a chart, diagram or photo read by the vision model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<u32>,
    /// Where that picture sits on the page, `[x, y, w, h]` in PDF points from the
    /// bottom-left corner, when the page's drawing commands tell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_bbox: Option<[u32; 4]>,
    /// A subtitle or transcript cue's `[start_ms, end_ms]`. Not written itself: a
    /// provenance that takes this locator copies it to its own `start_ms` and `end_ms`
    /// ([`Provenance::set_doc`]), which every output format carries.
    #[serde(skip)]
    pub span_ms: Option<[u64; 2]>,
}

impl DocLocator {
    pub fn is_empty(&self) -> bool {
        *self == DocLocator::default()
    }

    /// Short human form: `page 3`, `slide 2, notes`, `Sales!A1:D20`, `chapter 4, Origins`,
    /// `meeting.vtt, line 7, 00:00:05-00:00:08`.
    pub fn describe(&self) -> String {
        self.describe_timed(self.span_ms.map(|[s, e]| (s, Some(e))))
    }

    /// [`Self::describe`] with a media time span (a subtitle cue) in place of the
    /// timestamp.
    pub fn describe_timed(&self, span: Option<(u64, Option<u64>)>) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(p) = self.page {
            parts.push(format!("page {p}"));
        }
        if let Some(i) = self.image {
            parts.push(format!("image {i}"));
        }
        if let Some(s) = self.slide {
            parts.push(format!("slide {s}"));
        }
        match (&self.sheet, &self.cell_range) {
            (Some(s), Some(r)) => parts.push(format!("{s}!{r}")),
            (Some(s), None) => parts.push(format!("sheet {s}")),
            (None, Some(r)) => parts.push(r.clone()),
            (None, None) => {}
        }
        if let Some(c) = self.chapter {
            parts.push(format!("chapter {c}"));
        }
        if let Some(p) = self.paragraph {
            parts.push(format!("paragraph {p}"));
        }
        if let Some(s) = &self.section {
            parts.push(s.clone());
        }
        if let Some(f) = &self.file {
            parts.insert(0, f.clone());
        }
        if let Some(c) = self.cell {
            parts.push(format!("cell {c}"));
        }
        if let Some(l) = self.line {
            parts.push(format!("line {l}"));
        }
        match span {
            Some((s, e)) => parts.push(oa_span(s, e)),
            None => {
                if let Some(t) = &self.timestamp {
                    parts.push(t.clone());
                }
            }
        }
        if let Some(t) = &self.thread {
            parts.push(format!("thread {t}"));
        }
        if let Some(p) = &self.pointer {
            parts.push(p.clone());
        }
        parts.join(", ")
    }

    /// True when only `file` is set: the locator names the file but no place in it.
    pub fn file_only(&self) -> bool {
        self.file.is_some()
            && DocLocator {
                file: None,
                ..self.clone()
            }
            .is_empty()
    }
}

/// `00:00:05-00:00:08`, or the start alone when the end is missing or not after it.
fn oa_span(start_ms: u64, end_ms: Option<u64>) -> String {
    match end_ms.filter(|e| *e > start_ms) {
        Some(e) => format!("{}-{}", format_timestamp(start_ms), format_timestamp(e)),
        None => format_timestamp(start_ms),
    }
}

impl Provenance {
    /// Sets where the fact sits; a subtitle cue's time span also becomes the
    /// provenance's `start_ms` and `end_ms`.
    pub fn set_doc(&mut self, doc: DocLocator) {
        if let Some([s, e]) = doc.span_ms {
            self.start_ms = Some(s);
            self.end_ms = Some(e);
        }
        self.doc = doc;
    }

    /// A provenance with only the modality set.
    pub fn empty(modality: Modality) -> Self {
        Self {
            modality,
            chunk_id: None,
            char_start: None,
            char_end: None,
            frame_index: None,
            start_ms: None,
            end_ms: None,
            evidence: None,
            bbox: None,
            verified: None,
            doc: DocLocator::default(),
        }
    }

    pub fn to_locator(&self) -> String {
        if self.doc.file_only() {
            // A plain file inside an archive: its name, then the place in it.
            let rest = Provenance {
                doc: DocLocator::default(),
                ..self.clone()
            }
            .to_locator();
            let file = self.doc.file.as_deref().unwrap_or("");
            if rest == self.modality.as_str() {
                return file.to_string();
            }
            return format!("{file}, {rest}");
        }
        if !self.doc.is_empty() {
            // A cue's span, from this provenance (it survives a JSON round trip) or the
            // locator.
            let span = self
                .start_ms
                .map(|s| (s, self.end_ms))
                .or(self.doc.span_ms.map(|[s, e]| (s, Some(e))));
            return self.doc.describe_timed(span);
        }
        if let Some(start_ms) = self.start_ms {
            let start_s = format_timestamp(start_ms);
            if let Some(end_ms) = self.end_ms {
                if end_ms > start_ms {
                    return format!("{start_s}-{}", format_timestamp(end_ms));
                }
            }
            return start_s;
        }
        if let Some(frame) = self.frame_index {
            return format!("frame {frame}");
        }
        if let (Some(s), Some(e)) = (self.char_start, self.char_end) {
            return format!("chars {s}-{e}");
        }
        if let Some(cid) = self.chunk_id {
            return format!("chunk {cid}");
        }
        self.modality.as_str().to_string()
    }
}

pub fn format_timestamp(ms: u64) -> String {
    let total_secs = ms / 1000;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    format!("{hours:02}:{mins:02}:{secs:02}")
}

/// Whether an extracted fact still holds. A fact with no status is current.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactStatus {
    /// An older value the source corrects, amends or replaces, or one whose
    /// `valid_until` ends where a newer fact of the same key starts.
    Superseded,
    /// A fact the source withdraws, cancels or voids.
    Retracted,
}

impl FactStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            FactStatus::Superseded => "superseded",
            FactStatus::Retracted => "retracted",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub id: String,
    #[serde(rename = "type")]
    pub entity_type: String,
    #[serde(default)]
    pub properties: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub provenance: Vec<Provenance>,
    /// Calibrated probability (0..1) that this fact is supported by the source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Where the fact comes from and what let it through; set by the engine. Boxed: a
    /// fact without one (until it is written) takes 8 bytes for it, not 96.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Box<FactLineage>>,
    /// `superseded` when the source corrects or replaces this fact, `retracted` when it
    /// withdraws it; absent for a current fact. See [`crate::pipeline::fact_status`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<FactStatus>,
    /// Why the source withdrew the fact, quoted from it (only with `status: retracted`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retracted_reason: Option<String>,
    /// A table, SQL, RDF, a graph label or the schema gave `entity_type`, not a model.
    /// Read by [`crate::pipeline::lineage::TypedBy`] for `property_graph`'s `by`; never
    /// read from input, so no reply or plugin can claim it. Kept apart from `lineage`
    /// because a verifier rewrites `accepted_by`, and a table's rows in a document a model
    /// also read share that run's models. It sits in the struct's padding.
    #[serde(skip)]
    pub typed_by_source: bool,
}

/// The audit trail of one fact: the source file, the algorithm and models that produced
/// it, and the check that accepted it. Same shape in every output format.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct FactLineage {
    /// BLAKE3 hash (hex) of the uploaded file's bytes.
    pub source_blake3: String,
    /// Extraction strategy name, such as `grounded_v17` or a plugin's name.
    pub strategy: String,
    /// Models that read the part this fact comes from (`deterministic` when none did).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// The check that accepted the fact: `exact_quote_verifier`, `fuzzy_quote_verifier`,
    /// `symbolic_parser`, `decision_model`, `vision_model`, `model`, `plugin:<name>`,
    /// or `unchecked` (verifier `off`).
    pub accepted_by: String,
    /// The lineage a fact read back from this engine's own output (`-f graphml`,
    /// `-f neo4j_csv`, `-f mermaid`) carried there: the file, places and check it first
    /// came from, kept apart from the fact's properties.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_from: Option<Box<DerivedFrom>>,
}

/// Where a fact read back from this engine's own graph output first came from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct DerivedFrom {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source_blake3: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub strategy: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub accepted_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    /// The places it was stated (`x.ics, line 8`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locators: Vec<String>,
    /// The quotes that stated it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidences: Vec<String>,
}

impl DerivedFrom {
    pub fn is_empty(&self) -> bool {
        *self == DerivedFrom::default()
    }
}

impl FactLineage {
    /// `(key, value)` pairs for formats that write one attribute per field.
    pub fn pairs(&self) -> [(&'static str, String); 4] {
        [
            ("source_blake3", self.source_blake3.clone()),
            ("strategy", self.strategy.clone()),
            ("models", self.models.join(",")),
            ("accepted_by", self.accepted_by.clone()),
        ]
    }

    /// A lineage that holds only [`FactLineage::derived_from`], set by a reader before the
    /// engine knows the run: the run's fields are stamped in, `derived_from` is kept.
    pub fn pending(derived_from: DerivedFrom) -> Self {
        FactLineage {
            derived_from: Some(Box::new(derived_from)),
            ..FactLineage::default()
        }
    }

    /// True for a lineage [`FactLineage::pending`] made that has not been stamped yet.
    pub fn is_pending(&self) -> bool {
        self.source_blake3.is_empty()
            && self.strategy.is_empty()
            && self.accepted_by.is_empty()
            && self.derived_from.is_some()
    }

    /// Folds another part's lineage of the same fact in: models and checks are unioned.
    pub fn absorb(&mut self, other: &FactLineage) {
        for m in &other.models {
            if !self.models.contains(m) {
                self.models.push(m.clone());
            }
        }
        if !self.accepted_by.split('+').any(|a| a == other.accepted_by) {
            self.accepted_by = format!("{}+{}", self.accepted_by, other.accepted_by);
        }
    }
}

impl Entity {
    pub fn display_name(&self) -> Option<String> {
        self.display_key()
            .and_then(|k| self.properties.get(k)?.as_str().map(str::to_string))
    }

    /// The property [`Entity::display_name`] reads: the first of `name`, `title`, `label`
    /// and `id` that holds non-blank text.
    pub fn display_key(&self) -> Option<&'static str> {
        ["name", "title", "label", "id"].into_iter().find(|key| {
            matches!(self.properties.get(*key), Some(Value::String(s)) if !s.trim().is_empty())
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Relation {
    pub id: String,
    #[serde(rename = "type")]
    pub relation_type: String,
    pub source_id: String,
    pub target_id: String,
    /// The entity ids of an n-ary relation fact by role (`property_graph` 1.4), written
    /// `{role: id}`, or `{role: [id, ...]}` for a role with several entities, as Meta
    /// Ontology Lean (MOL-120) reads it. `source_id` and `target_id` are then the first
    /// ids of the schema's first two roles. Empty (and left out) for a binary fact.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "role_ids")]
    pub roles: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub properties: BTreeMap<String, Value>,
    #[serde(default)]
    pub provenance: Vec<Provenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Where the fact comes from and what let it through; set by the engine. Boxed: a
    /// fact without one (until it is written) takes 8 bytes for it, not 96.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Box<FactLineage>>,
    /// `superseded` when the source corrects or replaces this fact, `retracted` when it
    /// withdraws it; absent for a current fact. See [`crate::pipeline::fact_status`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<FactStatus>,
    /// Why the source withdrew the fact, quoted from it (only with `status: retracted`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retracted_reason: Option<String>,
}

/// `Relation::roles` as Meta Ontology Lean reads it: one id as a string, several as a list.
mod role_ids {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    #[derive(Serialize, Deserialize)]
    #[serde(untagged)]
    enum Ids<'a> {
        One(std::borrow::Cow<'a, str>),
        Many(Vec<String>),
    }

    pub fn serialize<S: Serializer>(
        roles: &BTreeMap<String, Vec<String>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let out: BTreeMap<&str, Ids<'_>> = roles
            .iter()
            .map(|(k, ids)| {
                let v = match ids.as_slice() {
                    [one] => Ids::One(one.as_str().into()),
                    many => Ids::Many(many.to_vec()),
                };
                (k.as_str(), v)
            })
            .collect();
        out.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<String, Vec<String>>, D::Error> {
        let raw: BTreeMap<String, Ids<'static>> = BTreeMap::deserialize(d)?;
        Ok(raw
            .into_iter()
            .map(|(k, v)| {
                let ids = match v {
                    Ids::One(one) => vec![one.into_owned()],
                    Ids::Many(many) => many,
                };
                (k, ids)
            })
            .collect())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProposedExtensions {
    #[serde(default)]
    pub entity_types: Vec<ProposedEntityType>,
    #[serde(default)]
    pub relation_types: Vec<ProposedRelationType>,
}

impl ProposedExtensions {
    pub fn is_empty(&self) -> bool {
        self.entity_types.is_empty() && self.relation_types.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProposedEntityType {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub suggested_entities: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProposedRelationType {
    pub name: String,
    pub source: String,
    pub target: String,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionMeta {
    pub input_modality: Modality,
    pub schema_mode: SchemaMode,
    pub extraction_strategy: String,
    pub cache_hit: bool,
    pub provider: String,
    pub model_used: String,
    pub elapsed_ms: u64,
    /// Cost of the model calls made for this request, priced by the frozen price table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_in: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_out: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_calls: Option<u64>,
    /// Highest routing rung used: `deterministic`, `small` or `escalated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    /// Problems the run worked around or could not fix, in plain English (a chunk that
    /// failed, a pivot table left unread). Empty for a clean run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// True when part of the input could not be extracted (see `warnings` and the
    /// `chunk_failed` held facts): the result is incomplete.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub partial: bool,
    /// BLAKE3 hash (hex) of the uploaded file, so a result can be tied to its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_blake3: Option<String>,
    /// Caller-supplied facts about the source (`kind`, `author`, `trust`...), passed
    /// through unchanged. The engine never weighs or filters by them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_tags: BTreeMap<String, String>,
    /// Evidence verifier the run used (`exact`, `fuzzy`, `off` or a plugin's name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<String>,
    /// What the schema file said it was made from (Meta Ontology Lean's `derived_from`:
    /// tool, report SHA-256, number of sources). Present only when the schema had it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_derived_from: Option<SchemaLineage>,
    /// What the schema's export said it left out (Meta Ontology Lean's `not_exported`:
    /// `not_carried` counts by rule kind and the names it could not type), as written.
    /// Present only when the schema had it and it states a loss.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_not_exported: Option<serde_json::Value>,
    /// Types and properties of the schema that no data can fill, each with a minimal set of
    /// rules that cannot be kept together. Present only when the schema has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schema_contradictions: Vec<crate::schema::contradictions::SchemaContradiction>,
    /// Property `same_as` pairs that add a rule one side did not state, or that leave no
    /// possible pair. Present only when the schema has one. Does not raise
    /// `contract_version`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub property_rule_added: Vec<crate::schema::property_rules::PropertyRuleAdded>,
    /// The encoding a non-UTF-8 input was read with, by its WHATWG name
    /// (`windows-1251`, `Shift_JIS`, `UTF-16LE`). Absent for UTF-8 input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_encoding: Option<String>,
    /// How `source_encoding` was chosen: `bom`, `declared` (the content type, an HTML
    /// `<meta>` or an XML declaration), `override` (`--encoding`, `options.encoding`) or
    /// `detected`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_encoding_method: Option<String>,
    /// Counts of an entity-typing run (`entity_typing` option): only on that path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_typing: Option<EntityTypingStats>,
}

/// What an entity-typing run did with the things it was given: how many were sent to the
/// model, typed (one class or more), left empty, sent back once for a repair, and
/// dropped because the repair answer was still wrong.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct EntityTypingStats {
    pub sent: usize,
    pub typed: usize,
    pub empty: usize,
    pub sent_back: usize,
    pub dropped: usize,
    pub model: String,
    pub batch_size: usize,
}

/// Why a candidate fact was withheld from the verified output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum HeldReason {
    EvidenceNotFound,
    TypeConflict,
    LowAgreement,
    InferredOnly,
    EscalationCap,
    /// Broke the user's schema (missing required property, cardinality, constraint).
    SchemaViolation,
    /// A part of the input whose extraction failed even after splitting it; the held
    /// fact names its char range.
    ChunkFailed,
    /// The source states two incompatible facts (two CEOs of one company, two values of
    /// one property); `detail` lists the candidates with their quotes.
    Conflict,
    /// Named only by a pronoun or a description (`she`, `the company`) that could not be
    /// tied to a named entity.
    UnresolvedReference,
}

impl HeldReason {
    pub const ALL: [HeldReason; 9] = [
        HeldReason::EvidenceNotFound,
        HeldReason::TypeConflict,
        HeldReason::LowAgreement,
        HeldReason::InferredOnly,
        HeldReason::EscalationCap,
        HeldReason::SchemaViolation,
        HeldReason::ChunkFailed,
        HeldReason::Conflict,
        HeldReason::UnresolvedReference,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            HeldReason::EvidenceNotFound => "evidence_not_found",
            HeldReason::TypeConflict => "type_conflict",
            HeldReason::LowAgreement => "low_agreement",
            HeldReason::InferredOnly => "inferred_only",
            HeldReason::EscalationCap => "escalation_cap",
            HeldReason::SchemaViolation => "schema_violation",
            HeldReason::ChunkFailed => "chunk_failed",
            HeldReason::Conflict => "conflict",
            HeldReason::UnresolvedReference => "unresolved_reference",
        }
    }
}

/// A candidate fact that failed verification. Kept apart from `entities`/`relations`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeldFact {
    /// `entity`, `relation`, or `property`: one value of a fact the schema did not let in
    /// (`detail` has `property`, `value`, `expected`, `rule`).
    pub kind: String,
    #[serde(rename = "type")]
    pub fact_type: String,
    /// Entity name, or `source -> target` names for a relation.
    pub name: String,
    pub reason: HeldReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// Extra facts about the hold: the competing candidates of a `conflict` with their
    /// quotes, or the error of a `chunk_failed` part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<Value>,
    /// The two ends of a held relation (empty for an entity), written beside `name`.
    #[serde(flatten, default)]
    pub ends: HeldEnds,
}

/// Both ends of a held relation, so a reader types it without looking `name` up.
/// `source_id` / `target_id` are set only when that end is among the output's
/// `entities`; names and types are set whenever they are known.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HeldEnds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_name: Option<String>,
}

impl HeldEnds {
    /// Ends of `r`, typed and named from `entities` (the candidates the strategy read,
    /// kept or not). Ids are left for [`resolve_held_ends`] to check against the output.
    pub fn of(r: &Relation, entities: &[Entity]) -> Self {
        let end = |id: &str| {
            let e = entities.iter().find(|e| e.id == id);
            (
                Some(id.to_string()),
                e.map(|e| e.entity_type.clone()),
                e.and_then(|e| e.display_name()),
            )
        };
        let (source_id, source_type, source_name) = end(&r.source_id);
        let (target_id, target_type, target_name) = end(&r.target_id);
        Self {
            source_id,
            target_id,
            source_type,
            target_type,
            source_name,
            target_name,
        }
    }
}

fn norm_name(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Fills the ends of every held relation against the final `entities`: an end keeps
/// its id only when that entity is in the output, else gets the id of the one output
/// entity with its name (and type, when known); names come from `name` (`A -> B`) and
/// types from the matched entity when the strategy did not set them. Run once on the
/// finished result, after any step that renames ids.
pub fn resolve_held_ends(ir: &mut OntologyIR) {
    // Only held relations have ends; without one, no index of the entities is built.
    if !ir.held.iter().any(|h| h.kind == "relation") {
        return;
    }
    let by_id: HashMap<&str, &Entity> = ir.entities.iter().map(|e| (e.id.as_str(), e)).collect();
    let mut by_name: HashMap<String, Vec<&Entity>> = HashMap::new();
    for e in &ir.entities {
        if let Some(n) = e.display_name() {
            by_name.entry(norm_name(&n)).or_default().push(e);
        }
    }
    // An end that is itself held (as an entity) still has a type there.
    let mut held_types: HashMap<String, Option<String>> = HashMap::new();
    for h in ir.held.iter().filter(|h| h.kind == "entity") {
        held_types
            .entry(norm_name(&h.name))
            .and_modify(|t| {
                if t.as_deref() != Some(h.fact_type.as_str()) {
                    *t = None;
                }
            })
            .or_insert_with(|| Some(h.fact_type.clone()));
    }
    let (mut filled, mut unresolved) = (0usize, 0usize);
    for h in ir.held.iter_mut().filter(|h| h.kind == "relation") {
        let parsed = h.name.split_once(" -> ");
        let ends = &mut h.ends;
        for source in [true, false] {
            let (id, ty, name) = if source {
                (
                    &mut ends.source_id,
                    &mut ends.source_type,
                    &mut ends.source_name,
                )
            } else {
                (
                    &mut ends.target_id,
                    &mut ends.target_type,
                    &mut ends.target_name,
                )
            };
            if name.is_none() {
                *name = parsed.map(|(s, t)| if source { s } else { t }.trim().to_string());
            }
            let hit = id
                .as_deref()
                .and_then(|i| by_id.get(i).copied())
                .or_else(|| {
                    let n = norm_name(name.as_deref()?);
                    let c: Vec<&&Entity> = by_name
                        .get(&n)?
                        .iter()
                        .filter(|e| ty.as_deref().is_none_or(|t| e.entity_type == t))
                        .collect();
                    (c.len() == 1).then(|| *c[0])
                });
            match hit {
                Some(e) => {
                    *id = Some(e.id.clone());
                    ty.get_or_insert_with(|| e.entity_type.clone());
                }
                None => {
                    *id = None;
                    if ty.is_none() {
                        *ty = name
                            .as_deref()
                            .and_then(|n| held_types.get(&norm_name(n)).cloned().flatten());
                    }
                }
            }
            if ty.is_some() {
                filled += 1;
            } else {
                unresolved += 1;
            }
        }
    }
    if filled + unresolved > 0 {
        tracing::debug!(filled, unresolved, "held relation ends resolved");
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SourceMetadata {
    pub title: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub published_on: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// BLAKE3 hash (hex) of the uploaded file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blake3: Option<String>,
    /// Caller-supplied source tags, unchanged (see [`ExtractionMeta::source_tags`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
    /// The note's path in the user's Obsidian vault, relative to it (POSIX), when the
    /// input is a note there: auto-ontology-mcp's `index_vault` then leaves it to this
    /// source instead of indexing it a second time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Passage {
    pub text: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    pub locator: String,
    #[serde(default)]
    pub terms: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryItem {
    pub name: String,
    pub definition: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OntologyIR {
    pub meta: ExtractionMeta,
    pub schema: OntologySchema,
    pub entities: Vec<Entity>,
    pub relations: Vec<Relation>,
    #[serde(default)]
    pub proposed_extensions: ProposedExtensions,
    #[serde(default)]
    pub source: SourceMetadata,
    #[serde(default)]
    pub passages: Vec<Passage>,
    #[serde(default)]
    pub glossary: Vec<GlossaryItem>,
    /// Unverified candidates with the reason they were held back (grounded strategies only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<HeldFact>,
}

/// `s` in Unicode NFC: a name typed on macOS (decomposed Hangul, `e` + accent) is the
/// same key as the one typed elsewhere. Borrows when `s` is already NFC (the usual case).
pub fn nfc(s: &str) -> std::borrow::Cow<'_, str> {
    use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};
    match is_nfc_quick(s.chars()) {
        IsNormalized::Yes => std::borrow::Cow::Borrowed(s),
        _ => std::borrow::Cow::Owned(s.nfc().collect()),
    }
}

/// [`nfc`] of every string in `v`, nested ones too.
pub fn nfc_value(v: Value) -> Value {
    match v {
        Value::String(s) => match nfc(&s) {
            std::borrow::Cow::Borrowed(_) => Value::String(s),
            std::borrow::Cow::Owned(n) => Value::String(n),
        },
        Value::Array(a) => Value::Array(a.into_iter().map(nfc_value).collect()),
        Value::Object(m) => Value::Object(m.into_iter().map(|(k, v)| (k, nfc_value(v))).collect()),
        other => other,
    }
}

/// Stable id of an entity: its type and its identity (schema key values, else its
/// normalized name, in NFC), hashed. The same entity gets the same id in every run and every
/// document, and two different entities never share one by accident of extraction order.
pub fn stable_entity_id(entity_type: &str, identity: &str) -> String {
    let mut prefix: String = entity_type
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect();
    if prefix.is_empty() {
        prefix.push('e');
    }
    let key: String = nfc(identity)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let h = blake3::hash(format!("{entity_type}\u{0}{key}").as_bytes());
    format!("{prefix}_{}", &h.to_hex()[..12])
}

/// Stable id of a relation from its type and its two ends' ids.
pub fn stable_relation_id(relation_type: &str, source_id: &str, target_id: &str) -> String {
    let h = blake3::hash(format!("{relation_type}\u{0}{source_id}\u{0}{target_id}").as_bytes());
    format!("rel_{}", &h.to_hex()[..12])
}

/// Use the complete declared key, then a unique property, display name or local id.
pub fn entity_identity(schema: &OntologySchema, e: &Entity) -> String {
    if e.properties.contains_key("recorded_at") || e.properties.contains_key("superseded_at") {
        return serde_json::to_string(&e.properties).expect("JSON properties");
    }
    identity::identity(schema, e)
        .or_else(|| e.display_name())
        .unwrap_or_else(|| e.id.clone())
}

fn add_opt<T: std::ops::Add<Output = T> + Copy>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x + y),
        (x, None) => x,
        (None, y) => y,
    }
}

/// Extra identifiers used when linking document parts, after resolving names
/// and explicit schema keys. An address can also appear as a name or alias.
fn part_identifiers(e: &Entity) -> Vec<(String, String, String)> {
    let ty = e.entity_type.clone();
    let mut keys = Vec::new();
    let mut push = |kind: &str, raw: &str| {
        let v = raw.trim().to_lowercase();
        if !v.is_empty() {
            keys.push((ty.clone(), kind.to_string(), v));
        }
    };
    if let Some(name) = e.display_name() {
        if name.contains('@') && !name.contains(' ') {
            push("email", &name);
        }
    } else {
        push("id", &e.id);
    }
    for a in &e.aliases {
        if a.contains('@') && !a.contains(' ') {
            push("email", a);
        }
    }
    for prop in ["email", "doi", "uid"] {
        if let Some(v) = e.properties.get(prop) {
            match v {
                Value::String(s) => push(prop, s),
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            push(prop, s);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    keys
}

fn looks_like_email_stub(s: &str) -> bool {
    let t = s.trim();
    t.contains('@') && !t.contains(' ')
}

/// Facts the parts of one input are merged into, with where each value was stated.
struct Merged {
    /// `(type, property)` pairs the schema declares as `array`: their values are unioned.
    multi: HashSet<(String, String)>,
    entity_origins: conflict::Origins,
    relation_origins: conflict::Origins,
    /// `(type, source, target)` -> position in `relations`, so a duplicate is found in O(1).
    relation_index: HashMap<(String, String, String), usize>,
    /// Key properties per entity type of the caller's schema: a name that only repeats one
    /// yields to the name the entity's own row gives. Empty without a schema.
    keys: HashMap<String, Vec<String>>,
    held: Vec<HeldFact>,
}

impl Merged {
    fn new(schema: &OntologySchema, user_schema: bool) -> Self {
        let array = |p: &crate::schema::PropertyDef| p.prop_type.eq_ignore_ascii_case("array");
        let mut multi = HashSet::new();
        for t in &schema.entity_types {
            for (k, p) in &t.properties {
                if array(p) {
                    multi.insert((t.name.clone(), k.clone()));
                }
            }
        }
        for t in &schema.relation_types {
            for (k, p) in &t.properties {
                if array(p) {
                    multi.insert((t.name.clone(), k.clone()));
                }
            }
        }
        Self {
            multi,
            entity_origins: Default::default(),
            relation_origins: Default::default(),
            relation_index: HashMap::new(),
            keys: schema
                .entity_types
                .iter()
                .filter(|_| user_schema)
                .map(|t| (t.name.clone(), t.keys.clone()))
                .collect(),
            held: Vec::new(),
        }
    }

    /// True when `name` only repeats a key of `e` (`U1`, from a cell that references it).
    fn name_is_key(&self, e: &Entity, name: &str) -> bool {
        self.keys.get(&e.entity_type).is_some_and(|keys| {
            keys.iter().filter(|k| *k != "name").any(|k| {
                e.properties
                    .get(k)
                    .is_some_and(|v| crate::serializer::value_text(v).trim() == name.trim())
            })
        })
    }

    fn hold(&mut self, clash: conflict::Clash, fact_type: String, name: String) {
        info!(
            fact_type = %fact_type,
            property = %clash.property,
            kept = %clash.kept.0,
            dropped = %clash.dropped.0,
            kept_file = %clash.file(false),
            dropped_file = %clash.file(true),
            "parts state different values of one fact; the first part's value is kept and the other held as a conflict"
        );
        let property = clash.property.clone();
        let hold = clash.into_hold(format!("{fact_type}.{property}"), name);
        self.held.push(hold);
    }

    /// Folds `e` into merged entity `t`, at position `pos`.
    fn entity_into(&mut self, pos: usize, t: &mut Entity, e: Entity) {
        // Names that differ become aliases, not conflicts.
        let (tkey, ekey) = (t.display_key(), e.display_key());
        // Promote a human name over an email-address stub (e.g. `priya@acme.example` -> `Priya Natarajan`).
        let old_name = t.display_name();
        let new_name = e.display_name();
        if let (Some(old), Some(new)) = (old_name, new_name) {
            if (looks_like_email_stub(&old) && !looks_like_email_stub(&new))
                || (self.name_is_key(t, &old) && !self.name_is_key(&e, &new))
            {
                if !t.aliases.contains(&old) {
                    t.aliases.push(old);
                }
                t.properties.insert("name".to_string(), Value::String(new));
            } else if !old.eq_ignore_ascii_case(&new) && !t.aliases.contains(&new) {
                t.aliases.push(new);
            }
        }
        for a in e.aliases {
            if !t.aliases.contains(&a)
                && t.display_name().is_none_or(|n| !n.eq_ignore_ascii_case(&a))
            {
                t.aliases.push(a);
            }
        }
        let ty = t.entity_type.clone();
        let clashes = self.entity_origins.fold(
            pos,
            &mut t.properties,
            &t.provenance,
            e.properties,
            &e.provenance,
            |k| k == "name" || Some(k) == tkey || Some(k) == ekey,
            |k| self.multi.contains(&(ty.clone(), k.to_string())),
        );
        if !clashes.is_empty() {
            let name = t.display_name().unwrap_or_else(|| t.id.clone());
            for c in clashes {
                self.hold(c, ty.clone(), name.clone());
            }
        }
        t.provenance.extend(e.provenance);
        t.typed_by_source |= e.typed_by_source;
        t.confidence = match (t.confidence, e.confidence) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        match (&mut t.lineage, &e.lineage) {
            (Some(a), Some(b)) => a.absorb(b),
            (None, Some(b)) => t.lineage = Some(b.clone()),
            _ => {}
        }
    }

    /// Adds `r` to `relations`, or folds it into the relation of the same type and ends.
    /// Returns `r` back when it is new, for the caller to place.
    fn relation_into(
        &mut self,
        relations: &mut [Relation],
        entities: &[Entity],
        r: Relation,
    ) -> Option<Relation> {
        let key = (
            r.relation_type.clone(),
            r.source_id.clone(),
            r.target_id.clone(),
        );
        let Some(&pos) = self.relation_index.get(&key) else {
            return Some(r);
        };
        let t = &mut relations[pos];
        let ty = t.relation_type.clone();
        let clashes = self.relation_origins.fold(
            pos,
            &mut t.properties,
            &t.provenance,
            r.properties,
            &r.provenance,
            |_| false,
            |k| self.multi.contains(&(ty.clone(), k.to_string())),
        );
        if !clashes.is_empty() {
            let ends = HeldEnds::of(t, entities);
            let end = |n: &Option<String>, id: &str| n.clone().unwrap_or_else(|| id.to_string());
            let name = format!(
                "{} -> {}",
                end(&ends.source_name, &t.source_id),
                end(&ends.target_name, &t.target_id)
            );
            for c in clashes {
                self.hold(c, ty.clone(), name.clone());
                if let Some(h) = self.held.last_mut() {
                    h.ends = ends.clone();
                }
            }
        }
        t.provenance.extend(r.provenance);
        match (&mut t.lineage, &r.lineage) {
            (Some(a), Some(b)) => a.absorb(b),
            (None, Some(b)) => t.lineage = Some(b.clone()),
            _ => {}
        }
        None
    }

    /// Records `r`, about to be pushed at `pos` of the relations.
    fn place_relation(&mut self, pos: usize, r: &Relation) {
        self.relation_index
            .entry((
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            ))
            .or_insert(pos);
        self.relation_origins.push(r.provenance.len());
    }
}

/// The file a part was read from, for messages: its facts' file, else its title.
fn part_file(ir: &OntologyIR) -> String {
    ir.entities
        .iter()
        .flat_map(|e| &e.provenance)
        .chain(ir.relations.iter().flat_map(|r| &r.provenance))
        .find_map(|p| p.doc.file.clone())
        .unwrap_or_else(|| ir.source.title.clone())
}

/// Folds the property definitions of a later part's type into the merged type's. A
/// property declared with another datatype keeps the first one and adds a warning.
fn merge_property_defs(
    existing: &mut BTreeMap<String, crate::schema::PropertyDef>,
    incoming: &BTreeMap<String, crate::schema::PropertyDef>,
    ty: &str,
    files: (&str, &str),
    warnings: &mut Vec<String>,
) {
    for (pk, pv) in incoming {
        match existing.get(pk) {
            None => {
                existing.insert(pk.clone(), pv.clone());
            }
            Some(old) if !old.prop_type.eq_ignore_ascii_case(&pv.prop_type) => {
                warn!(
                    fact_type = %ty,
                    property = %pk,
                    kept = %old.prop_type,
                    dropped = %pv.prop_type,
                    kept_file = %files.0,
                    dropped_file = %files.1,
                    "parts declare different datatypes for one property; the first is kept"
                );
                let w = format!(
                    "schema: {ty}.{pk} is {} in {} but {} in {}; kept {}",
                    old.prop_type, files.0, pv.prop_type, files.1, old.prop_type
                );
                if !warnings.contains(&w) {
                    warnings.push(w);
                }
            }
            Some(_) => {}
        }
    }
}

/// Merges the results of a document's parts (its text, each sheet, its page images, or
/// multiple files in a folder/archive) into one graph. Schema keys and unique properties
/// take priority over names, aliases and contact identifiers. Merged entities keep
/// every provenance. Ids that clash get a `_p<N>` suffix.
///
/// Parts are merged in the order given (a folder's path order). When two parts state
/// different values of one property of the same entity or relation, the first part's
/// value is kept and the other is held as a `property` fact with reason `conflict`,
/// naming both values, their quotes and files. Values that only differ in form (a number
/// and its text, Unicode form, spacing or case) are not conflicts; array properties take
/// the union. A property one part declares with another datatype keeps the first one and
/// adds a `meta.warnings` line.
pub fn merge_parts(parts: Vec<OntologyIR>) -> Option<OntologyIR> {
    merge(parts, false)
}

/// [`merge_parts`] for parts read under the caller's schema, whose keys are declared, not
/// inferred: an entity another file names only by its key (`U1` in `assignments.csv`) takes
/// the name its own row gives (`Ann` in `users.csv`), whichever file comes first.
pub fn merge_parts_with_schema(parts: Vec<OntologyIR>) -> Option<OntologyIR> {
    merge(parts, true)
}

fn merge(parts: Vec<OntologyIR>, user_schema: bool) -> Option<OntologyIR> {
    let mut it = parts.into_iter();
    let mut base = it.next()?;
    if it.len() == 0 {
        return Some(base);
    }
    let base_file = part_file(&base);
    let mut schema_warnings = Vec::new();
    for ir in it.as_slice() {
        let file = part_file(ir);
        for et in &ir.schema.entity_types {
            if let Some(existing) = base
                .schema
                .entity_types
                .iter_mut()
                .find(|x| x.name == et.name)
            {
                merge_property_defs(
                    &mut existing.properties,
                    &et.properties,
                    &et.name,
                    (&base_file, &file),
                    &mut schema_warnings,
                );
                for key in &et.keys {
                    if !existing.keys.contains(key) {
                        existing.keys.push(key.clone());
                    }
                }
                for syn in &et.synonyms {
                    if !existing.synonyms.contains(syn) {
                        existing.synonyms.push(syn.clone());
                    }
                }
            } else {
                base.schema.entity_types.push(et.clone());
            }
        }
        for rt in &ir.schema.relation_types {
            if let Some(existing) = base
                .schema
                .relation_types
                .iter_mut()
                .find(|x| x.name == rt.name)
            {
                merge_property_defs(
                    &mut existing.properties,
                    &rt.properties,
                    &rt.name,
                    (&base_file, &file),
                    &mut schema_warnings,
                );
            } else {
                base.schema.relation_types.push(rt.clone());
            }
        }
    }
    base.meta.warnings.extend(schema_warnings);

    // Resolve across all parts before consuming any. A later part may reveal
    // a second candidate for a name that looked unambiguous in the first two.
    let roots = {
        let entities = base
            .entities
            .iter()
            .chain(it.as_slice().iter().flat_map(|ir| &ir.entities));
        let mut groups = identity::Groups::new(&base.schema, entities.clone());
        let mut index = HashMap::new();
        let mut links = Vec::new();
        for (i, e) in entities.enumerate() {
            for key in part_identifiers(e) {
                if let Some(j) = index.insert(key, i) {
                    links.push((i, j));
                }
            }
        }
        groups.join(links);
        groups.roots
    };
    let mut m = Merged::new(&base.schema, user_schema);

    // Collapse base entities that a later part bridged into the same group.
    let mut root_to_pos: HashMap<usize, usize> = HashMap::new();
    let mut base_remap: HashMap<String, String> = HashMap::new();
    let base_entities_in = std::mem::take(&mut base.entities);
    let mut entity_idx = 0usize;
    for e in base_entities_in {
        let root = roots[entity_idx];
        entity_idx += 1;
        if let Some(&pos) = root_to_pos.get(&root) {
            let t = &mut base.entities[pos];
            base_remap.insert(e.id.clone(), t.id.clone());
            m.entity_into(pos, t, e);
        } else {
            let pos = base.entities.len();
            root_to_pos.insert(root, pos);
            m.entity_origins.push(e.provenance.len());
            base.entities.push(e);
        }
    }
    let base_rels_in = std::mem::take(&mut base.relations);
    for mut r in base_rels_in {
        if !base_remap.is_empty() {
            r.source_id = base_remap.get(&r.source_id).cloned().unwrap_or(r.source_id);
            r.target_id = base_remap.get(&r.target_id).cloned().unwrap_or(r.target_id);
        }
        if let Some(r) = m.relation_into(&mut base.relations, &base.entities, r) {
            m.place_relation(base.relations.len(), &r);
            base.relations.push(r);
        }
    }

    let mut ids: std::collections::HashSet<String> =
        base.entities.iter().map(|e| e.id.clone()).collect();
    let mut rel_ids: std::collections::HashSet<String> =
        base.relations.iter().map(|r| r.id.clone()).collect();

    for (k, ir) in it.enumerate() {
        let part_no = k + 2;
        let mut remap: HashMap<String, String> = HashMap::new();
        for e in ir.entities {
            let root = roots[entity_idx];
            entity_idx += 1;
            if let Some(&i) = root_to_pos.get(&root) {
                let t = &mut base.entities[i];
                remap.insert(e.id.clone(), t.id.clone());
                m.entity_into(i, t, e);
            } else {
                let mut e = e;
                let old = e.id.clone();
                if ids.contains(&e.id) {
                    e.id = format!("{}_p{part_no}", e.id);
                }
                ids.insert(e.id.clone());
                remap.insert(old, e.id.clone());
                let pos = base.entities.len();
                root_to_pos.insert(root, pos);
                m.entity_origins.push(e.provenance.len());
                base.entities.push(e);
            }
        }
        for mut r in ir.relations {
            r.source_id = remap.get(&r.source_id).cloned().unwrap_or(r.source_id);
            r.target_id = remap.get(&r.target_id).cloned().unwrap_or(r.target_id);
            let Some(mut r) = m.relation_into(&mut base.relations, &base.entities, r) else {
                continue;
            };
            if rel_ids.contains(&r.id) {
                r.id = format!("{}_p{part_no}", r.id);
            }
            rel_ids.insert(r.id.clone());
            m.place_relation(base.relations.len(), &r);
            base.relations.push(r);
        }
        for et in ir.proposed_extensions.entity_types {
            if !base
                .proposed_extensions
                .entity_types
                .iter()
                .any(|x| x.name == et.name)
            {
                base.proposed_extensions.entity_types.push(et);
            }
        }
        for rt in ir.proposed_extensions.relation_types {
            if !base
                .proposed_extensions
                .relation_types
                .iter()
                .any(|x| x.name == rt.name)
            {
                base.proposed_extensions.relation_types.push(rt);
            }
        }
        for g in ir.glossary {
            if !base.glossary.iter().any(|x| x.name == g.name) {
                base.glossary.push(g);
            }
        }
        base.passages.extend(ir.passages);
        base.held.extend(ir.held);
        let m = &mut base.meta;
        m.elapsed_ms += ir.meta.elapsed_ms;
        m.cache_hit &= ir.meta.cache_hit;
        m.cost_usd = add_opt(m.cost_usd, ir.meta.cost_usd);
        m.tokens_in = add_opt(m.tokens_in, ir.meta.tokens_in);
        m.tokens_out = add_opt(m.tokens_out, ir.meta.tokens_out);
        m.ai_calls = add_opt(m.ai_calls, ir.meta.ai_calls);
        let rank = |r: &Option<String>| match r.as_deref() {
            Some("escalated") => 3,
            Some("small") => 2,
            Some("deterministic") => 1,
            _ => 0,
        };
        if rank(&ir.meta.route) > rank(&m.route) {
            m.route = ir.meta.route;
        }
        // A model's name beats the placeholder of a part no model read.
        if m.model_used == "deterministic" {
            m.model_used = ir.meta.model_used;
        }
        m.partial |= ir.meta.partial;
        m.warnings.extend(ir.meta.warnings);
        if base.source.summary.is_none() {
            base.source.summary = ir.source.summary;
        }
    }
    if !m.held.is_empty() {
        warn!(
            conflicts = m.held.len(),
            "parts of the input disagree on property values; the dropped values are held as conflicts"
        );
        base.held.append(&mut m.held);
    }
    Some(base)
}

/// True for ids already made by [`stable_entity_id`] (`person_0123456789ab`).
pub fn is_stable_id(id: &str) -> bool {
    id.rsplit_once('_').is_some_and(|(p, h)| {
        !p.is_empty() && h.len() == 12 && h.chars().all(|c| c.is_ascii_hexdigit())
    })
}

/// Document-independent id of every entity, keyed by its id in `ir`: kept when already
/// stable, else [`stable_entity_id`] of its type and identity, so run-local ids
/// (`ent_1`, `ent_3_p2`) never leak into graph formats. Two entities that would share
/// one id get `_2`, `_3`... in entity order, so ids stay unique within a result.
pub fn stable_id_map(ir: &OntologyIR) -> std::collections::HashMap<String, String> {
    let mut taken = std::collections::HashSet::with_capacity(ir.entities.len());
    let mut out = std::collections::HashMap::with_capacity(ir.entities.len());
    for e in &ir.entities {
        if out.contains_key(&e.id) {
            continue;
        }
        let base = if is_stable_id(&e.id) {
            e.id.clone()
        } else {
            stable_entity_id(&e.entity_type, &entity_identity(&ir.schema, e))
        };
        let mut id = base.clone();
        let mut k = 2;
        while !taken.insert(id.clone()) {
            id = format!("{base}_{k}");
            k += 1;
        }
        out.insert(e.id.clone(), id);
    }
    out
}
