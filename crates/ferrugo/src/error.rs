//! The facade's single public error type.

use core::fmt;

use ferrugo_common::Diagnostic;

/// The result type returned by the facade's convenience functions.
pub type Result<T> = core::result::Result<T, Error>;

/// An error aggregating the diagnostics that caused a parse (or other operation) to fail.
#[derive(Clone, Debug)]
pub struct Error {
    diagnostics: Vec<Diagnostic>,
}

impl Error {
    /// Wraps a set of diagnostics into an error.
    #[must_use]
    pub fn new(diagnostics: Vec<Diagnostic>) -> Error {
        Error { diagnostics }
    }

    /// The underlying diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Consumes the error, returning its diagnostics.
    #[must_use]
    pub fn into_diagnostics(self) -> Vec<Diagnostic> {
        self.diagnostics
    }

    /// The number of error-level diagnostics.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.diagnostics.iter().filter(|d| d.is_error()).count()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let errors = self.error_count();
        writeln!(f, "{errors} error(s) while processing Rust source:")?;
        for diag in self.diagnostics.iter().filter(|d| d.is_error()) {
            writeln!(f, "  {}: {}", diag.level.as_str(), diag.message)?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}
