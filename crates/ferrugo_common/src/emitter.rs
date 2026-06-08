//! Rendering diagnostics for humans.
//!
//! [`Emitter`] is the pluggable backend; [`HumanEmitter`] writes rustc-style messages to
//! any [`std::io::Write`]. Emission is best-effort: write errors are swallowed rather
//! than panicking, in keeping with the no-panic contract.

use std::io::{self, Write};

use crate::diagnostic::Diagnostic;
use crate::source_map::SourceMap;

/// A backend that renders diagnostics.
pub trait Emitter {
    /// Renders one diagnostic. `source_map`, when present, is used to turn spans into
    /// `file:line:col` locations and source snippets.
    fn emit(&mut self, diag: &Diagnostic, source_map: Option<&SourceMap>);

    /// Renders a batch of diagnostics.
    fn emit_all(&mut self, diags: &[Diagnostic], source_map: Option<&SourceMap>) {
        for d in diags {
            self.emit(d, source_map);
        }
    }
}

/// Writes human-readable, rustc-flavoured diagnostics to a writer.
#[derive(Debug)]
pub struct HumanEmitter<W> {
    writer: W,
}

impl<W: Write> HumanEmitter<W> {
    /// Wraps an arbitrary writer.
    pub fn new(writer: W) -> HumanEmitter<W> {
        HumanEmitter { writer }
    }

    /// Unwraps the inner writer.
    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl HumanEmitter<io::Stderr> {
    /// An emitter targeting standard error.
    #[must_use]
    pub fn stderr() -> HumanEmitter<io::Stderr> {
        HumanEmitter::new(io::stderr())
    }
}

impl<W: Write> Emitter for HumanEmitter<W> {
    fn emit(&mut self, diag: &Diagnostic, source_map: Option<&SourceMap>) {
        let code = diag.code.map_or_else(String::new, |c| format!("[E{:04}]", c.0));
        let _ = writeln!(self.writer, "{}{code}: {}", diag.level.as_str(), diag.message);

        if let Some(span) = diag.primary_span() {
            if let Some(sm) = source_map {
                let _ = writeln!(self.writer, "  --> {}", sm.span_to_string(span));
                if let Some(snippet) = sm.span_to_snippet(span) {
                    if !snippet.contains('\n') {
                        let _ = writeln!(self.writer, "   | {snippet}");
                    }
                }
            }
        }

        for label in diag.labels.iter().filter(|l| !l.primary) {
            if let Some(sm) = source_map {
                let _ = writeln!(self.writer, "  ::: {} — {}", sm.span_to_string(label.span), label.message);
            } else if !label.message.is_empty() {
                let _ = writeln!(self.writer, "   = {}", label.message);
            }
        }

        for note in &diag.notes {
            let _ = writeln!(self.writer, "  = note: {note}");
        }

        for sug in &diag.suggestions {
            let _ = writeln!(self.writer, "  = help: {} (`{}`)", sug.message, sug.replacement);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostic::ErrorCode;
    use crate::span::{BytePos, Span};

    #[test]
    fn renders_message_and_location() {
        let mut sm = SourceMap::new();
        let _ = sm.new_source_file("a.rs", "let x = @;\n");
        let span = Span::new(BytePos(8), BytePos(9));
        let diag = Diagnostic::error("unknown token").with_code(ErrorCode::UNKNOWN_TOKEN).with_primary(span, "here");

        let mut buf = Vec::new();
        HumanEmitter::new(&mut buf).emit(&diag, Some(&sm));
        let out = String::from_utf8(buf).unwrap_or_default();
        assert!(out.contains("error[E0003]: unknown token"));
        assert!(out.contains("a.rs:1:9"));
    }
}
