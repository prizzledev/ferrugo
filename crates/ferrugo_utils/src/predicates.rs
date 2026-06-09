//! Read-only query helpers over AST nodes.

use ferrugo_ast::{Attribute, Block, Expr, ExprKind, Ident, Path, Type, TypeKind, Visibility, VisibilityKind};

/// Whether `path` is exactly the `::`-joined `parts` (ignoring generic args).
#[must_use]
pub fn path_matches(path: &Path, parts: &[&str]) -> bool {
    path.segments.len() == parts.len()
        && path.segments.iter().zip(parts).all(|(seg, part)| seg.ident.name == **part)
}

/// Whether `ident`'s name equals `name`.
#[must_use]
pub fn ident_is(ident: &Ident, name: &str) -> bool {
    ident.name == name
}

/// Whether a visibility is `pub`.
#[must_use]
pub fn is_pub(vis: &Visibility) -> bool {
    matches!(vis.kind, VisibilityKind::Public)
}

/// Whether any attribute's path is the single identifier `name` (e.g. `has_attr(attrs, "test")`).
#[must_use]
pub fn has_attr(attrs: &[Attribute], name: &str) -> bool {
    attrs.iter().any(|a| a.path.as_ident().is_some_and(|id| id.name == name))
}

/// Whether `ty` is the unit type `()`.
#[must_use]
pub fn is_unit_type(ty: &Type) -> bool {
    matches!(&ty.kind, TypeKind::Tuple(elems) if elems.is_empty())
}

/// If `ty` is a path type, returns its path.
#[must_use]
pub fn type_as_path(ty: &Type) -> Option<&Path> {
    match &ty.kind {
        TypeKind::Path(path) => Some(path),
        _ => None,
    }
}

/// If `expr` is a path expression, returns its path.
#[must_use]
pub fn expr_as_path(expr: &Expr) -> Option<&Path> {
    match &expr.kind {
        ExprKind::Path(path) => Some(path),
        _ => None,
    }
}

/// Whether a block has no statements.
#[must_use]
pub fn is_empty_block(block: &Block) -> bool {
    block.stmts.is_empty()
}
