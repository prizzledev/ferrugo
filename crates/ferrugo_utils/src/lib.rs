//! Ergonomic helpers for working with the ferrugo AST: concise [builders](builders) for
//! synthesizing nodes, read-only [predicates](predicates) for querying them, span-insensitive
//! structural [equality](eq), and a small set of exemplar [passes](passes) built on the generated
//! visitors.
//!
//! These sit one level above `ferrugo_ast`/`ferrugo_visit`: the AST crate stays minimal (a handful
//! of constructors), while the higher-level sugar a codemod actually reaches for lives here. Import
//! [`prelude`]`::*` for the common surface.
//!
//! ```
//! use ferrugo_utils::prelude::*;
//!
//! // Build `foo(1, "two")` from scratch.
//! let e = call(path_expr(&["foo"]), vec![int(1), string("two")]);
//! assert!(expr_as_path(&e).is_none());
//! ```

pub mod builders;
pub mod eq;
pub mod passes;
pub mod predicates;
pub mod prelude;
