//! # ferrugo_common
//!
//! The shared foundation every ferrugo crate builds on:
//!
//! * [`span`] — [`BytePos`] and [`Span`], the coordinate system for the whole AST.
//! * [`atom`] — [`Atom`], an interned, `Copy`, `Send + Sync` string handle.
//! * [`source_map`] — [`SourceMap`]/[`SourceFile`], position → `file:line:col` resolution.
//! * [`diagnostic`] / [`sink`] / [`emitter`] — the two-channel error model (recoverable
//!   diagnostics through a [`DiagnosticSink`], fatal failures as [`FatalError`]).
//! * [`comments`] — the comment side-table kept out of the AST.
//! * [`edition`] — the [`Edition`] a source is interpreted under.
//! * [`sync`] — `Rc`/`Arc` aliases gated on the `concurrent` feature.
//!
//! This crate contains no `unsafe` and never panics on malformed input.

pub mod atom;
pub mod comments;
pub mod diagnostic;
pub mod edition;
pub mod emitter;
pub mod sink;
pub mod source_map;
pub mod span;
pub mod sync;

pub use atom::{Atom, kw};
pub use comments::{
    Comment, CommentKind, CommentPlacement, Comments, DocStyle, NoopComments, SingleThreadedComments,
};
pub use diagnostic::{Applicability, Diagnostic, ErrorCode, Label, Level, Suggestion};
pub use edition::Edition;
pub use emitter::{Emitter, HumanEmitter};
pub use sink::{DiagnosticSink, ErrorGuaranteed, FatalError, Handler, NoopSink, PResult};
pub use source_map::{LineCol, SourceFile, SourceMap};
pub use span::{BytePos, DUMMY_SP, Span, Spanned, span_eq};
pub use sync::{Lock, Lrc};
