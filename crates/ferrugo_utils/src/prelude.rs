//! One glob import for the common codemod surface: builders, predicates, structural equality,
//! the exemplar passes, and the visitor entry traits.
//!
//! ```
//! use ferrugo_utils::prelude::*;
//!
//! let mut e = call(path_expr(&["old"]), vec![int(1)]);
//! rename_ident(&mut e, "old", "new");
//! ```

pub use crate::builders::{
    bind, binary, block, boolean, call, field, ident, int, let_stmt, method_call, path, path_expr,
    reference, semi, string, ty_path,
};
pub use crate::eq::{SpanFree, ast_eq};
pub use crate::passes::{RenameIdent, add_derive, rename_ident};
pub use crate::predicates::{
    expr_as_path, has_attr, ident_is, is_empty_block, is_pub, is_unit_type, path_matches,
    type_as_path,
};

pub use ferrugo_visit::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};
