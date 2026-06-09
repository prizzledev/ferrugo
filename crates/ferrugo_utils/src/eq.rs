//! Structural AST equality.
//!
//! Because [`Span`](ferrugo_common::Span)'s `PartialEq` is *constant* (position-insensitive),
//! the derived `PartialEq` on every AST node already compares **structurally** — two trees
//! are equal iff they have the same shape regardless of source positions. [`ast_eq`] is the
//! discoverable name for that. [`SpanFree`] wraps a node so its `Debug`/`PartialEq` document
//! that intent for snapshots.

use core::fmt;

/// Structural (span-insensitive) equality of two AST nodes. Equivalent to `a == b` — the
/// derived equality already ignores spans — exposed as a self-documenting helper.
#[must_use]
pub fn ast_eq<T: PartialEq>(a: &T, b: &T) -> bool {
    a == b
}

/// A wrapper whose equality and `Debug` are explicitly span-insensitive, for snapshot tests
/// where only structure matters.
#[derive(Clone, Copy)]
pub struct SpanFree<T>(pub T);

impl<T: PartialEq> PartialEq for SpanFree<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T: Eq> Eq for SpanFree<T> {}

impl<T: fmt::Debug> fmt::Debug for SpanFree<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrugo_common::{BytePos, Span};

    #[test]
    fn structural_eq_ignores_spans() {
        // Two idents with the same name but different spans are structurally equal.
        let a = ferrugo_ast::Ident { name: ferrugo_common::Atom::new("x"), span: Span::new(BytePos(0), BytePos(1)), is_raw: false };
        let b = ferrugo_ast::Ident { name: ferrugo_common::Atom::new("x"), span: Span::new(BytePos(50), BytePos(51)), is_raw: false };
        assert!(ast_eq(&a, &b));
        assert_eq!(SpanFree(a), SpanFree(b));
    }
}
