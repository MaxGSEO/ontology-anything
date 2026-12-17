//! Apache Parquet, read row group by row group through the Arrow reader into the
//! columnar rows of [`super::columnar`]: a flat file is read like an uploaded CSV file
//! (each row's locator is its CSV line, line 1 the header), a file with struct, list or
//! map columns like JSON Lines (one row per line, nested values as JSON Pointers).
//!
//! The upload's own buffer is shared with the reader (no copy of the file), and every
//! row is read. Row groups whose decoded size would pass the text limit are left out
//! with a warning, so a small file of highly compressed pages cannot expand without end.

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tracing::{debug, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{self, Kind, Rows};

pub const PARQUET_MIME: &str = "application/vnd.apache.parquet";

/// Fewest rows per Arrow batch.
const MIN_BATCH_ROWS: usize = 8192;
/// Decoded bytes a batch aims at: a whole row group when it fits. Buffers this large go
/// back to the system when freed, where many small batches leave the allocator holding
/// freed memory through the rest of the run (150,000 rows on macOS: 387 MB peak against
/// 415 MB with 8192-row batches, and 413 MB for the same rows as CSV).
const BATCH_BYTES: i64 = 32 << 20;

/// `PAR1` at both ends of the file.
pub fn is_parquet(data: &[u8]) -> bool {
    data.len() >= 12 && data.starts_with(b"PAR1") && data.ends_with(b"PAR1")
}

pub(crate) fn read(data: &[u8], cfg: &PreprocessingConfig) -> Result<Rows> {
    if !data.ends_with(b"PAR1") {
        return Err(EngineError::InvalidMedia(format!(
            "parquet file is cut off at byte {}: its footer (schema and row groups) is missing",
            data.len()
        )));
    }
    let bytes = super::shared_bytes(data);
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(|e| {
        EngineError::InvalidMedia(format!(
            "parquet footer is damaged (file of {} bytes): {e}",
            data.len()
        ))
    })?;
    let meta = builder.metadata().clone();
    let (columns, nested) = columnar::arrow_columns(builder.schema());
    let mut rows = Rows::new(Kind::Parquet, columns, nested, cfg);
    rows.total = usize::try_from(meta.file_metadata().num_rows()).ok();

    // Row groups in order while their decoded size fits the text limit.
    let cap = columnar::max_text_bytes() as i64;
    let mut size = 0i64;
    let mut groups = Vec::new();
    let mut skipped = 0usize;
    for (i, rg) in meta.row_groups().iter().enumerate() {
        size = size.saturating_add(rg.total_byte_size().max(0));
        if groups.is_empty() || size <= cap {
            groups.push(i);
        } else {
            skipped += usize::try_from(rg.num_rows()).unwrap_or(0);
        }
    }
    // Rows per batch from the widest row group's decoded bytes per row.
    let per_row = groups
        .iter()
        .map(|&g| {
            let rg = meta.row_group(g);
            rg.total_byte_size().max(1) / rg.num_rows().max(1)
        })
        .max()
        .unwrap_or(1)
        .max(1);
    let batch = usize::try_from(BATCH_BYTES / per_row)
        .unwrap_or(MIN_BATCH_ROWS)
        .max(MIN_BATCH_ROWS);
    debug!(
        batch_rows = batch,
        row_groups = meta.num_row_groups(),
        read = groups.len(),
        decoded_bytes = size,
        "parquet row groups planned"
    );
    let reader = builder
        .with_row_groups(groups.clone())
        .with_batch_size(batch)
        .build()
        .map_err(|e| EngineError::InvalidMedia(format!("cannot read parquet rows: {e}")))?;
    let mut full = false;
    for batch in reader {
        match batch {
            Ok(b) if full => rows.skip(b.num_rows()),
            Ok(b) => full = !rows.push_batch(&b),
            Err(e) => {
                // Which row group: rows read so far against the groups' row counts.
                let mut seen = 0usize;
                let group = groups
                    .iter()
                    .find(|&&g| {
                        seen += usize::try_from(meta.row_group(g).num_rows()).unwrap_or(0);
                        seen > rows.len()
                    })
                    .copied()
                    .unwrap_or(0);
                let at = meta
                    .row_group(group)
                    .columns()
                    .first()
                    .map_or(0, |c| c.byte_range().0);
                warn!(row_group = group, at, rows = rows.len(), error = %e, "parquet row group not read");
                if rows.is_empty() {
                    return Err(EngineError::InvalidMedia(format!(
                        "parquet row group {} at byte {at} is damaged: {e}",
                        group + 1
                    )));
                }
                rows.warnings.push(format!(
                    "parquet: row group {} at byte {at} is damaged ({e}); the {} rows before it were read",
                    group + 1,
                    rows.len()
                ));
                return Ok(rows);
            }
        }
    }
    rows.skip(skipped);
    Ok(rows)
}
