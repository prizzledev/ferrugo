//! # ferrugo
//!
//! A from-scratch, swc-style toolchain for **parsing, transforming, and generating Rust
//! source code**. Add this one crate and you get the whole pipeline:
//!
//! * [`parse_file`] / [`parse_file_recoverable`] — source → typed [`ast::Crate`]
//! * [`visit`]/[`visit_mut`] and the [`prelude`] traits — walk or rewrite the AST
//! * [`to_string`] — AST → formatted Rust
//!
//! ```
//! use ferrugo::prelude::*;
//!
//! // Parse, rewrite every `old` identifier to `new`, and print it back.
//! struct Rename;
//! impl VisitMut for Rename {
//!     fn visit_mut_ident(&mut self, id: &mut Ident) {
//!         if id.name == "old" { id.name = Atom::new("new"); }
//!     }
//! }
//!
//! let mut krate = ferrugo::parse_file("fn old() {}").unwrap();
//! krate.visit_mut_with(&mut Rename);
//! assert!(ferrugo::to_string(&krate).contains("fn new()"));
//! ```
//!
//! Everything is stable Rust, contains no `unsafe`, and never panics on malformed input —
//! recoverable problems surface as diagnostics through [`parse_file_recoverable`].

pub use ferrugo_ast as ast;
pub use ferrugo_codegen as codegen;
pub use ferrugo_common as common;
pub use ferrugo_lexer as lexer;
pub use ferrugo_parser as parse;
pub use ferrugo_visit as visit;

mod error;
pub use error::{Error, Result};
pub use ferrugo_parser::Parsed;

use ferrugo_ast::{Crate, Expr, Item};
use ferrugo_codegen::{Config, Emit};
use ferrugo_common::Edition;
use ferrugo_visit::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};

fn collapse<T>(parsed: Parsed<T>) -> Result<T> {
    if parsed.has_errors() {
        Err(Error::new(parsed.diagnostics))
    } else {
        Ok(parsed.node)
    }
}

/// Parses a whole source file, failing if there is any error diagnostic.
///
/// # Errors
///
/// Returns the collected diagnostics if the source does not parse cleanly. Use
/// [`parse_file_recoverable`] to obtain a best-effort AST alongside the diagnostics.
pub fn parse_file(src: &str) -> Result<Crate> {
    collapse(ferrugo_parser::parse_file(src, Edition::default()))
}

/// Parses a whole source file, always returning a best-effort AST plus any diagnostics.
#[must_use]
pub fn parse_file_recoverable(src: &str) -> Parsed<Crate> {
    ferrugo_parser::parse_file(src, Edition::default())
}

/// Parses a single expression.
///
/// # Errors
///
/// Returns the collected diagnostics if the expression does not parse cleanly.
pub fn parse_expr(src: &str) -> Result<Expr> {
    collapse(ferrugo_parser::parse_expr(src, Edition::default()))
}

/// Parses a single item.
///
/// # Errors
///
/// Returns the collected diagnostics if the item does not parse cleanly.
pub fn parse_item(src: &str) -> Result<Item> {
    collapse(ferrugo_parser::parse_item(src, Edition::default()))
}

/// Pretty-prints any AST node with the default configuration.
#[must_use]
pub fn to_string<T: Emit>(node: &T) -> String {
    ferrugo_codegen::to_string(node, &Config::default())
}

/// Parses `src` and re-emits it with comments preserved — a comment-faithful reformat.
///
/// # Errors
///
/// Returns the collected diagnostics if the source does not parse cleanly.
pub fn reformat(src: &str) -> Result<String> {
    let (parsed, comments) = ferrugo_parser::parse_file_with_comments(src, Edition::default());
    if parsed.has_errors() {
        return Err(Error::new(parsed.diagnostics));
    }
    Ok(ferrugo_codegen::emit_file_with_comments(&parsed.node, &Config::default(), comments).code)
}

/// Pretty-prints any AST node with an explicit configuration.
#[must_use]
pub fn to_string_with<T: Emit>(node: &T, config: &Config) -> String {
    ferrugo_codegen::to_string(node, config)
}

/// Walks `node` with a read-only visitor.
pub fn visit<T, V>(node: &T, visitor: &mut V)
where
    T: VisitWith<V>,
    V: Visit,
{
    node.visit_with(visitor);
}

/// Rewrites `node` in place with a mutating visitor.
pub fn visit_mut<T, V>(node: &mut T, visitor: &mut V)
where
    T: VisitMutWith<V>,
    V: VisitMut,
{
    node.visit_mut_with(visitor);
}

/// Transforms `node` with a consuming folder (`T -> T`), the swc-style transform.
#[must_use]
pub fn transform<T, F>(node: T, folder: &mut F) -> T
where
    T: FoldWith<F>,
    F: Fold,
{
    node.fold_with(folder)
}

/// The glob-import surface for codemod and codegen authors.
pub mod prelude {
    pub use crate::{Error, Result, parse_expr, parse_file, parse_file_recoverable, to_string};
    pub use ferrugo_ast::{
        Attribute, BinOp, BinOpKind, Block, Crate, Expr, ExprKind, Fn, Ident, Item, ItemKind, Lit, LitKind,
        Local, Param, Pat, PatKind, Path, PathSegment, Stmt, StmtKind, Type, TypeKind, UnOp, UnOpKind,
        Visibility, VisibilityKind,
    };
    pub use ferrugo_common::{Atom, BytePos, DUMMY_SP, Edition, Span, Spanned};
    pub use ferrugo_visit::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};
}
