//! Maps a document part's character offsets and frame numbers back to pages, slides,
//! sheets and cells, after a strategy has run. Strategies stay unaware of documents.

use tracing::debug;

use crate::ir::{DocLocator, OntologyIR, Provenance};

#[derive(Debug, Clone, Default)]
pub struct LocatorMap {
    /// Text parts: `(char_start, char_end, locator)` in offset order.
    pub spans: Vec<(usize, usize, DocLocator)>,
    /// Image parts: the locator of each image chunk, by frame index.
    pub frames: Vec<DocLocator>,
    /// Char offset where each text chunk starts, for provenances that only carry a chunk id.
    pub chunk_starts: Vec<usize>,
    /// Text read line by line (a columnar file's rows): the char offset where each line
    /// starts, so a fact without a `line` gets the one its char offset falls on. Eight
    /// bytes a line, where a span would hold a whole locator.
    pub line_starts: Vec<usize>,
    /// The source record number each line of [`Self::line_starts`] holds (the header
    /// line holds none, `0`): a dBase, SPSS or Stata file whose rows were written as
    /// CSV, so a fact cites its record, not the CSV line. Empty otherwise.
    pub records: Vec<u32>,
}

impl LocatorMap {
    /// The locator for a char offset: the span holding it, or the last one before it.
    pub fn at_char(&self, pos: usize) -> Option<&DocLocator> {
        let i = self.spans.partition_point(|s| s.0 <= pos);
        self.spans.get(i.checked_sub(1)?).map(|s| &s.2)
    }

    pub fn lookup(&self, p: &Provenance) -> Option<&DocLocator> {
        if !self.frames.is_empty() {
            return self.frames.get(p.frame_index.or(p.chunk_id)?);
        }
        let pos = p
            .char_start
            .or_else(|| p.chunk_id.and_then(|c| self.chunk_starts.get(c).copied()))?;
        self.at_char(pos)
    }

    /// The 1-based line a char offset falls on, from [`Self::line_starts`].
    pub fn line_at(&self, pos: usize) -> Option<u32> {
        let i = self.line_starts.partition_point(|&s| s <= pos);
        let line = u32::try_from(i).ok().filter(|&l| l > 0)?;
        Some(self.record_of_line(line))
    }

    /// The line a fact cites for 1-based text `line`: the source record it holds, when
    /// the rows were read from records, else the line itself.
    pub fn record_of_line(&self, line: u32) -> u32 {
        match self.records.get(line as usize - 1) {
            Some(&r) if r > 0 => r,
            _ => line,
        }
    }

    /// Sets `p.doc` from the fact's own char range when it has one (a strategy may have
    /// copied its chunk's locator, which names only where the chunk starts), else keeps a
    /// locator already set, else uses the chunk's.
    fn fill(&self, p: &mut Provenance) -> bool {
        if !self.line_starts.is_empty() {
            if p.doc.line.is_none() {
                p.doc.line = p.char_start.and_then(|s| self.line_at(s));
            }
            return p.doc.line.is_some();
        }
        if self.frames.is_empty() {
            if let Some(loc) = p.char_start.and_then(|s| self.at_char(s)) {
                if p.doc != *loc {
                    debug!(char_start = ?p.char_start, from = %p.doc.describe(), to = %loc.describe(), "locator set from the fact's char range");
                    p.set_doc(loc.clone());
                }
                return true;
            }
        }
        if !p.doc.is_empty() {
            return true;
        }
        match self.lookup(p) {
            Some(loc) => {
                p.set_doc(loc.clone());
                // A frame number means nothing for a document page image.
                if !self.frames.is_empty() {
                    p.frame_index = None;
                }
                true
            }
            None => false,
        }
    }

    /// Sets the document locator on every provenance and passage of `ir`.
    pub fn apply(&self, ir: &mut OntologyIR) {
        let (mut hit, mut miss) = (0usize, 0usize);
        let mut count = |ok: bool| if ok { hit += 1 } else { miss += 1 };
        for e in &mut ir.entities {
            for p in &mut e.provenance {
                count(self.fill(p));
            }
        }
        for r in &mut ir.relations {
            for p in &mut r.provenance {
                count(self.fill(p));
            }
        }
        for h in &mut ir.held {
            if let Some(p) = h.provenance.as_mut() {
                count(self.fill(p));
            }
        }
        for ps in &mut ir.passages {
            let loc = if let Some(rest) = ps.locator.strip_prefix("chars ") {
                rest.split('-')
                    .next()
                    .and_then(|a| a.parse::<usize>().ok())
                    .and_then(|a| self.at_char(a))
            } else if let Some(rest) = ps.locator.strip_prefix("frame ") {
                rest.parse::<usize>().ok().and_then(|f| self.frames.get(f))
            } else if let Some(rest) = ps.locator.strip_prefix("chunk ") {
                rest.parse::<usize>()
                    .ok()
                    .and_then(|c| self.chunk_starts.get(c))
                    .and_then(|&a| self.at_char(a))
            } else {
                None
            };
            if let Some(l) = loc {
                ps.locator = l.describe();
            }
        }
        debug!(located = hit, unlocated = miss, "document locators applied");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Modality;

    #[test]
    fn finds_spans_and_frames() {
        let page = |n| DocLocator {
            page: Some(n),
            ..DocLocator::default()
        };
        let map = LocatorMap {
            spans: vec![(0, 10, page(1)), (10, 30, page(2))],
            frames: vec![],
            chunk_starts: vec![0, 12],
            line_starts: vec![],
            records: vec![],
        };
        assert_eq!(map.at_char(0), Some(&page(1)));
        assert_eq!(map.at_char(10), Some(&page(2)));
        assert_eq!(map.at_char(99), Some(&page(2)));
        let mut p = Provenance::empty(Modality::Text);
        p.chunk_id = Some(1);
        assert_eq!(map.lookup(&p), Some(&page(2)));

        let frames = LocatorMap {
            spans: vec![],
            frames: vec![page(4)],
            chunk_starts: vec![],
            line_starts: vec![],
            records: vec![],
        };

        // Lines: the line a fact's char offset falls on, kept when it has one already.
        let lines = LocatorMap {
            line_starts: vec![0, 12, 30],
            ..LocatorMap::default()
        };
        assert_eq!(lines.line_at(0), Some(1));
        assert_eq!(lines.line_at(29), Some(2));
        assert_eq!(lines.line_at(31), Some(3));
        let mut p = Provenance::empty(Modality::Text);
        p.char_start = Some(15);
        assert!(lines.fill(&mut p));
        assert_eq!(p.doc.line, Some(2));
        p.doc.line = Some(9);
        assert!(lines.fill(&mut p));
        assert_eq!(p.doc.line, Some(9));
        let mut p = Provenance::empty(Modality::Image);
        p.frame_index = Some(0);
        assert!(frames.fill(&mut p));
        assert_eq!(p.doc.page, Some(4));
        assert_eq!(p.frame_index, None);
        assert_eq!(p.to_locator(), "page 4");
    }
}
