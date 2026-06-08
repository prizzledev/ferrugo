//! The two error channels every ferrugo library uses.
//!
//! 1. **Recoverable** — malformed input. Library code pushes a [`Diagnostic`] to a
//!    [`DiagnosticSink`] and keeps going, producing a partial AST with `Err` recovery
//!    nodes. It does *not* return `Err`. [`Handler`] is the standard collecting sink.
//!
//! 2. **Fatal** — genuinely unrecoverable states (out of memory, the 4 GiB source cap).
//!    These surface as [`FatalError`]. Separately, [`PResult`] / [`ErrorGuaranteed`] is
//!    the *parser-internal* unwind-to-synchronisation-point signal: an `Err`
//!    [`ErrorGuaranteed`] is a token proving a diagnostic was already emitted.

use core::fmt;

use crate::diagnostic::{Diagnostic, ErrorCode, Level};
use crate::span::Span;

/// A destination for recoverable diagnostics.
pub trait DiagnosticSink {
    /// Records a diagnostic.
    fn emit(&mut self, diag: Diagnostic);

    /// Whether any error-level diagnostic has been emitted.
    fn has_errors(&self) -> bool;

    /// The number of error-level diagnostics emitted so far.
    fn err_count(&self) -> usize;
}

impl<T: DiagnosticSink + ?Sized> DiagnosticSink for &mut T {
    fn emit(&mut self, diag: Diagnostic) {
        (**self).emit(diag);
    }
    fn has_errors(&self) -> bool {
        (**self).has_errors()
    }
    fn err_count(&self) -> usize {
        (**self).err_count()
    }
}

/// The standard sink: collects every diagnostic in order for later rendering.
#[derive(Debug, Default)]
pub struct Handler {
    diagnostics: Vec<Diagnostic>,
    err_count: usize,
}

impl Handler {
    /// Creates an empty handler.
    #[must_use]
    pub fn new() -> Handler {
        Handler::default()
    }

    /// The diagnostics collected so far, in emission order.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Consumes the handler, yielding its diagnostics.
    #[must_use]
    pub fn into_diagnostics(self) -> Vec<Diagnostic> {
        self.diagnostics
    }

    /// Number of diagnostics of every level.
    #[must_use]
    pub fn len(&self) -> usize {
        self.diagnostics.len()
    }

    /// Whether nothing has been emitted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.diagnostics.is_empty()
    }
}

impl DiagnosticSink for Handler {
    fn emit(&mut self, diag: Diagnostic) {
        if diag.level.is_error() {
            self.err_count += 1;
        }
        self.diagnostics.push(diag);
    }

    fn has_errors(&self) -> bool {
        self.err_count > 0
    }

    fn err_count(&self) -> usize {
        self.err_count
    }
}

/// A sink that discards diagnostics but still tracks the error count.
#[derive(Debug, Default)]
pub struct NoopSink {
    err_count: usize,
}

impl DiagnosticSink for NoopSink {
    fn emit(&mut self, diag: Diagnostic) {
        if diag.level.is_error() {
            self.err_count += 1;
        }
    }
    fn has_errors(&self) -> bool {
        self.err_count > 0
    }
    fn err_count(&self) -> usize {
        self.err_count
    }
}

/// A zero-sized witness that an error diagnostic has already been emitted to a sink.
///
/// Functions return [`PResult`] to unwind to a recovery point without re-reporting.
/// Construct one only *after* emitting a diagnostic.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ErrorGuaranteed(());

impl ErrorGuaranteed {
    /// Asserts that a diagnostic has been emitted and produces the witness.
    #[inline]
    #[must_use]
    pub const fn new_unchecked() -> ErrorGuaranteed {
        ErrorGuaranteed(())
    }
}

/// The parser-internal result type: `Ok` with a value, or `Err` proving a diagnostic
/// was emitted and the parser should unwind to a synchronisation point.
pub type PResult<T> = Result<T, ErrorGuaranteed>;

/// A genuinely unrecoverable failure (out of memory, source-size cap exceeded).
#[derive(Clone, Debug)]
pub struct FatalError {
    pub span: Span,
    pub code: ErrorCode,
    pub message: String,
}

impl FatalError {
    /// Creates a fatal error.
    #[must_use]
    pub fn new(span: Span, code: ErrorCode, message: impl Into<String>) -> FatalError {
        FatalError { span, code, message: message.into() }
    }

    /// Renders this fatal error as a [`Diagnostic`].
    #[must_use]
    pub fn to_diagnostic(&self) -> Diagnostic {
        Diagnostic::new(Level::Bug, self.message.clone()).with_code(self.code).with_primary(self.span, "")
    }
}

impl fmt::Display for FatalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fatal error [E{:04}]: {}", self.code.0, self.message)
    }
}

impl std::error::Error for FatalError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handler_counts_only_errors() {
        let mut h = Handler::new();
        h.emit(Diagnostic::error("boom"));
        h.emit(Diagnostic::warning("meh"));
        assert!(h.has_errors());
        assert_eq!(h.err_count(), 1);
        assert_eq!(h.len(), 2);
    }

    #[test]
    fn dyn_sink_forwards_through_mut_ref() {
        let mut h = Handler::new();
        let sink: &mut dyn DiagnosticSink = &mut h;
        emit_one(sink);
        assert_eq!(h.err_count(), 1);
    }

    fn emit_one(sink: &mut dyn DiagnosticSink) {
        sink.emit(Diagnostic::error("via dyn"));
    }

    #[test]
    fn noop_sink_tracks_errors_without_storing() {
        let mut n = NoopSink::default();
        n.emit(Diagnostic::error("x"));
        assert!(n.has_errors());
    }
}
