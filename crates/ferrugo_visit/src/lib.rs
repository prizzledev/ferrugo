//! # ferrugo_visit
//!
//! The AST traversal surface, re-exported from the visitors generated over
//! [`ferrugo_ast`]. Implement one of these traits and override only the `visit_*` methods
//! you care about; the defaults recurse into children.
//!
//! ```
//! use ferrugo_visit::{VisitMut, VisitMutWith};
//! use ferrugo_ast::{Ident, Path, PathSegment};
//! use ferrugo_common::{Atom, DUMMY_SP};
//!
//! struct Rename;
//! impl VisitMut for Rename {
//!     fn visit_mut_ident(&mut self, id: &mut Ident) {
//!         if id.name == "old" { id.name = Atom::new("new"); }
//!     }
//! }
//!
//! let mut path = Path { span: DUMMY_SP, qself: None, segments: vec![
//!     PathSegment { span: DUMMY_SP, ident: Ident::from_str("old", DUMMY_SP), args: None },
//! ]};
//! path.visit_mut_with(&mut Rename);
//! assert_eq!(path.segments[0].ident.name, "new");
//! ```
//!
//! The consuming `Fold` family and pass-composition combinators (`chain!`, fixpoint)
//! arrive in a later phase; this crate currently surfaces the read-only and in-place
//! traversals that the vertical slice needs.

pub use ferrugo_ast::visit::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};
