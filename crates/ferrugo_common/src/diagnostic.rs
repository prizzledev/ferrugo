//! Structured, rustc-style diagnostics.
//!
//! A [`Diagnostic`] carries a level, a message, an optional error code, any number of
//! labelled spans, free-form notes, and machine-applicable suggestions. Library code
//! builds these and hands them to a [`DiagnosticSink`](crate::sink::DiagnosticSink);
//! an [`Emitter`](crate::emitter::Emitter) renders them for humans or tools.

use crate::span::Span;

/// Severity of a diagnostic.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Level {
    /// An internal compiler error — a bug in ferrugo itself.
    Bug,
    /// A hard error: the input is invalid.
    Error,
    /// A warning: suspicious but accepted.
    Warning,
    /// An informational note attached to another diagnostic.
    Note,
    /// A suggestion for how to fix the problem.
    Help,
}

impl Level {
    /// Whether a diagnostic at this level counts as a failure.
    #[must_use]
    pub const fn is_error(self) -> bool {
        matches!(self, Level::Bug | Level::Error)
    }

    /// The lowercase label used when rendering (`"error"`, `"warning"`, ...).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Level::Bug => "error: internal compiler error",
            Level::Error => "error",
            Level::Warning => "warning",
            Level::Note => "note",
            Level::Help => "help",
        }
    }
}

/// A stable numeric error code (rendered like `E0001`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ErrorCode(pub u16);

impl ErrorCode {
    /// The total registered source exceeded the 4 GiB position space.
    pub const SOURCE_TOO_LARGE: ErrorCode = ErrorCode(1);
    /// The lexer hit an unterminated block comment, string, or char literal.
    pub const UNTERMINATED: ErrorCode = ErrorCode(2);
    /// An unexpected character that cannot begin any token.
    pub const UNKNOWN_TOKEN: ErrorCode = ErrorCode(3);
    /// A malformed numeric, char, byte, or string literal.
    pub const INVALID_LITERAL: ErrorCode = ErrorCode(4);
    /// The parser expected one token but found another.
    pub const UNEXPECTED_TOKEN: ErrorCode = ErrorCode(5);
    /// A delimiter (`(`, `[`, `{`) was opened but never closed.
    pub const UNCLOSED_DELIMITER: ErrorCode = ErrorCode(6);
    /// Parser recursion exceeded the configured depth limit.
    pub const RECURSION_LIMIT: ErrorCode = ErrorCode(7);
}

/// How confident a [`Suggestion`] is that its replacement is correct.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Applicability {
    /// The replacement is definitely correct and can be applied automatically.
    MachineApplicable,
    /// The replacement may be incorrect; a human should review it.
    MaybeIncorrect,
    /// The replacement contains placeholders that must be filled in.
    HasPlaceholders,
    /// Confidence is unknown.
    Unspecified,
}

/// A span annotated with a message. The first *primary* label is the diagnostic's
/// main location.
#[derive(Clone, Debug)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub primary: bool,
}

/// A machine-applicable fix: replace `span` with `replacement`.
#[derive(Clone, Debug)]
pub struct Suggestion {
    pub span: Span,
    pub replacement: String,
    pub message: String,
    pub applicability: Applicability,
}

/// A single diagnostic message. Build with the constructors and `with_*` methods.
#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub level: Level,
    pub message: String,
    pub code: Option<ErrorCode>,
    pub labels: Vec<Label>,
    pub notes: Vec<String>,
    pub suggestions: Vec<Suggestion>,
}

impl Diagnostic {
    /// Creates a diagnostic at `level` with `message` and no spans.
    #[must_use]
    pub fn new(level: Level, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            level,
            message: message.into(),
            code: None,
            labels: Vec::new(),
            notes: Vec::new(),
            suggestions: Vec::new(),
        }
    }

    /// Shorthand for an [`Level::Error`] diagnostic.
    #[must_use]
    pub fn error(message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(Level::Error, message)
    }

    /// Shorthand for a [`Level::Warning`] diagnostic.
    #[must_use]
    pub fn warning(message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(Level::Warning, message)
    }

    /// An error with a primary label at `span`.
    #[must_use]
    pub fn span_error(span: Span, message: impl Into<String>) -> Diagnostic {
        let message = message.into();
        Diagnostic::error(message.clone()).with_primary(span, message)
    }

    /// Sets the error code.
    #[must_use]
    pub fn with_code(mut self, code: ErrorCode) -> Diagnostic {
        self.code = Some(code);
        self
    }

    /// Adds a primary label (the diagnostic's main location).
    #[must_use]
    pub fn with_primary(mut self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.labels.push(Label { span, message: message.into(), primary: true });
        self
    }

    /// Adds a secondary label.
    #[must_use]
    pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.labels.push(Label { span, message: message.into(), primary: false });
        self
    }

    /// Adds a free-form note.
    #[must_use]
    pub fn with_note(mut self, note: impl Into<String>) -> Diagnostic {
        self.notes.push(note.into());
        self
    }

    /// Adds a suggested fix.
    #[must_use]
    pub fn with_suggestion(mut self, suggestion: Suggestion) -> Diagnostic {
        self.suggestions.push(suggestion);
        self
    }

    /// Whether this diagnostic represents a failure.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.level.is_error()
    }

    /// The span of the first primary label, if any.
    #[must_use]
    pub fn primary_span(&self) -> Option<Span> {
        self.labels.iter().find(|l| l.primary).map(|l| l.span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::BytePos;

    #[test]
    fn builder_assembles_fields() {
        let sp = Span::new(BytePos(4), BytePos(8));
        let d = Diagnostic::error("bad token")
            .with_code(ErrorCode::UNKNOWN_TOKEN)
            .with_primary(sp, "here")
            .with_note("expected an identifier");
        assert!(d.is_error());
        assert_eq!(d.code, Some(ErrorCode::UNKNOWN_TOKEN));
        assert!(d.primary_span().is_some_and(|s| s.exact_eq(sp)));
        assert_eq!(d.notes.len(), 1);
    }

    #[test]
    fn warning_is_not_an_error() {
        assert!(!Diagnostic::warning("careful").is_error());
    }
}
