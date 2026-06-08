//! The [`SourceMap`]: a registry of source files sharing one global byte-position
//! space, with fast position → `file:line:col` resolution.
//!
//! Files are assigned increasing, non-overlapping [`BytePos`] ranges as they are
//! registered, so any position resolves to exactly one file by binary search. The total
//! registered size is capped at `u32::MAX`; [`SourceMap::new_source_file`] returns a
//! [`FatalError`] at the cap instead of panicking.

use core::fmt;

use crate::diagnostic::ErrorCode;
use crate::sink::FatalError;
use crate::span::{BytePos, DUMMY_SP, Span};
use crate::sync::Lrc;

/// A one-based line and zero-based (character) column.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LineCol {
    /// One-based line number.
    pub line: u32,
    /// Zero-based column, counted in `char`s (not bytes).
    pub col: u32,
}

impl fmt::Display for LineCol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Display columns one-based, matching editors and rustc.
        write!(f, "{}:{}", self.line, self.col + 1)
    }
}

/// A single registered source file.
#[derive(Debug)]
pub struct SourceFile {
    /// The file name or `<anon>` for in-memory sources.
    pub name: String,
    /// The full source text.
    pub src: String,
    /// Global position of this file's first byte.
    pub start_pos: BytePos,
    /// Global position one past this file's last byte.
    pub end_pos: BytePos,
    /// Byte offsets (relative to `start_pos`) of each line start; always begins with 0.
    line_starts: Vec<u32>,
}

impl SourceFile {
    /// Builds a source file occupying `[start_pos, start_pos + src.len())`.
    #[must_use]
    pub fn new(name: String, src: String, start_pos: BytePos) -> SourceFile {
        let line_starts = analyze_line_starts(&src);
        let end_pos = start_pos + u32::try_from(src.len()).unwrap_or(u32::MAX);
        SourceFile { name, src, start_pos, end_pos, line_starts }
    }

    /// Whether `pos` falls within this file.
    #[must_use]
    pub fn contains(&self, pos: BytePos) -> bool {
        pos.0 >= self.start_pos.0 && pos.0 <= self.end_pos.0
    }

    /// Resolves a global position to a line and column within this file.
    #[must_use]
    pub fn lookup_line_col(&self, pos: BytePos) -> LineCol {
        let offset = pos.0.saturating_sub(self.start_pos.0);
        let line_idx = match self.line_starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts.get(line_idx).copied().unwrap_or(0) as usize;
        let off = offset as usize;
        let col = self.src.get(line_start..off).map_or(0, |s| u32::try_from(s.chars().count()).unwrap_or(u32::MAX));
        LineCol { line: u32::try_from(line_idx).unwrap_or(u32::MAX).saturating_add(1), col }
    }

    /// The source text covered by `span`, if it lies within this file.
    #[must_use]
    pub fn span_to_snippet(&self, span: Span) -> Option<&str> {
        let lo = span.lo.0.checked_sub(self.start_pos.0)? as usize;
        let hi = span.hi.0.checked_sub(self.start_pos.0)? as usize;
        self.src.get(lo..hi)
    }

    /// The number of lines in the file.
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }
}

fn analyze_line_starts(src: &str) -> Vec<u32> {
    let mut starts = Vec::with_capacity(src.len() / 40 + 1);
    starts.push(0u32);
    for nl in memchr::memchr_iter(b'\n', src.as_bytes()) {
        starts.push(u32::try_from(nl).unwrap_or(u32::MAX).saturating_add(1));
    }
    starts
}

/// A registry of [`SourceFile`]s over a shared global position space.
#[derive(Debug, Default)]
pub struct SourceMap {
    files: Vec<Lrc<SourceFile>>,
    next_start: u32,
}

impl SourceMap {
    /// An empty source map.
    #[must_use]
    pub fn new() -> SourceMap {
        SourceMap::default()
    }

    /// Registers a new source file, allocating it the next free position range.
    ///
    /// Returns [`FatalError`] (rather than panicking) if registering this file would
    /// overflow the 4 GiB position space.
    ///
    /// # Errors
    ///
    /// Fails with [`ErrorCode::SOURCE_TOO_LARGE`] when the cap is exceeded.
    pub fn new_source_file(
        &mut self,
        name: impl Into<String>,
        src: impl Into<String>,
    ) -> Result<Lrc<SourceFile>, FatalError> {
        let src = src.into();
        let start = self.next_start;
        // Reserve len + 1 so adjacent files never share a boundary position.
        let needed = u64::from(start) + src.len() as u64 + 1;
        if needed > u64::from(u32::MAX) {
            return Err(FatalError::new(DUMMY_SP, ErrorCode::SOURCE_TOO_LARGE, "total source exceeds 4 GiB"));
        }
        let file = Lrc::new(SourceFile::new(name.into(), src, BytePos(start)));
        self.next_start = u32::try_from(needed).unwrap_or(u32::MAX);
        self.files.push(Lrc::clone(&file));
        Ok(file)
    }

    /// Finds the file containing `pos`.
    #[must_use]
    pub fn lookup_source_file(&self, pos: BytePos) -> Option<Lrc<SourceFile>> {
        if self.files.is_empty() {
            return None;
        }
        let idx = match self.files.binary_search_by(|f| f.start_pos.0.cmp(&pos.0)) {
            Ok(i) => i,
            Err(i) => i.checked_sub(1)?,
        };
        self.files.get(idx).map(Lrc::clone)
    }

    /// Resolves a position to a line and column.
    #[must_use]
    pub fn line_col(&self, pos: BytePos) -> Option<LineCol> {
        self.lookup_source_file(pos).map(|f| f.lookup_line_col(pos))
    }

    /// The source text covered by `span`.
    #[must_use]
    pub fn span_to_snippet(&self, span: Span) -> Option<String> {
        let file = self.lookup_source_file(span.lo)?;
        file.span_to_snippet(span).map(ToOwned::to_owned)
    }

    /// Renders `span`'s start as `file:line:col`.
    #[must_use]
    pub fn span_to_string(&self, span: Span) -> String {
        match self.lookup_source_file(span.lo) {
            Some(file) => {
                let lc = file.lookup_line_col(span.lo);
                format!("{}:{lc}", file.name)
            }
            None => "<unknown>".to_owned(),
        }
    }

    /// The registered files, in position order.
    #[must_use]
    pub fn files(&self) -> &[Lrc<SourceFile>] {
        &self.files
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_col_resolves_positions() {
        let mut sm = SourceMap::new();
        let f = sm.new_source_file("t.rs", "ab\ncde\nf").expect("within cap");
        assert_eq!(f.lookup_line_col(f.start_pos), LineCol { line: 1, col: 0 });
        // 'c' is on line 2, column 0.
        assert_eq!(f.lookup_line_col(f.start_pos + 3), LineCol { line: 2, col: 0 });
        // 'f' is on line 3, column 0.
        assert_eq!(f.lookup_line_col(f.start_pos + 7), LineCol { line: 3, col: 0 });
    }

    #[test]
    fn multibyte_columns_count_chars() {
        let mut sm = SourceMap::new();
        // 'é' is two bytes; the column after it should be 1 char, not 2 bytes.
        let f = sm.new_source_file("u.rs", "é!").expect("within cap");
        let pos = f.start_pos + 2; // byte offset of '!'
        assert_eq!(f.lookup_line_col(pos), LineCol { line: 1, col: 1 });
    }

    #[test]
    fn distinct_files_get_distinct_ranges() {
        let mut sm = SourceMap::new();
        let a = sm.new_source_file("a.rs", "aaa").expect("cap");
        let b = sm.new_source_file("b.rs", "bbb").expect("cap");
        assert!(b.start_pos.0 > a.end_pos.0);
        assert_eq!(sm.lookup_source_file(a.start_pos).map(|f| f.name.clone()), Some("a.rs".to_owned()));
        assert_eq!(sm.lookup_source_file(b.start_pos).map(|f| f.name.clone()), Some("b.rs".to_owned()));
    }

    #[test]
    fn snippet_and_string() {
        let mut sm = SourceMap::new();
        let f = sm.new_source_file("s.rs", "fn main() {}").expect("cap");
        let span = Span::new(f.start_pos, f.start_pos + 2);
        assert_eq!(sm.span_to_snippet(span).as_deref(), Some("fn"));
        assert_eq!(sm.span_to_string(span), "s.rs:1:1");
    }
}
