//! The comment side-table.
//!
//! Comments and whitespace are deliberately kept *out* of the AST. The lexer records
//! each comment here, keyed by the [`BytePos`] of the token it attaches to, classified
//! as leading or trailing. Codegen drains the table to re-emit comments at the right
//! places; transforms re-key it when they move nodes around.
//!
//! [`SingleThreadedComments`] uses `Rc<RefCell<..>>` so the same table can be shared
//! (cheaply cloned) between the lexer that fills it and the codegen that reads it.

use std::cell::RefCell;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use crate::atom::Atom;
use crate::span::{BytePos, Span};

/// Whether a comment is a `//` line comment or a `/* */` block comment.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CommentKind {
    Line,
    Block,
}

/// Whether a comment is a doc comment, and if so which kind.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DocStyle {
    /// An ordinary comment (`//`, `/* */`).
    None,
    /// An outer doc comment (`///`, `/** */`) documenting the item that follows.
    Outer,
    /// An inner doc comment (`//!`, `/*! */`) documenting the enclosing item.
    Inner,
}

/// Where a comment sits relative to the token it is keyed on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CommentPlacement {
    /// On its own line(s) before the token.
    Leading,
    /// On the same line, after the token.
    Trailing,
    /// Surrounded by blank lines, belonging to neither neighbour.
    Isolated,
}

/// A single recorded comment.
#[derive(Clone, Debug)]
pub struct Comment {
    pub kind: CommentKind,
    pub doc: DocStyle,
    pub placement: CommentPlacement,
    /// The comment's inner text (without the delimiters), interned.
    pub text: Atom,
    pub span: Span,
}

impl Comment {
    /// Whether this comment is a doc comment (outer or inner).
    #[must_use]
    pub fn is_doc(&self) -> bool {
        !matches!(self.doc, DocStyle::None)
    }
}

/// A store of comments keyed by attachment position.
///
/// Methods take `&self`; concrete implementations use interior mutability so the table
/// can be shared between producer and consumer.
pub trait Comments {
    /// Records a comment that leads the token at `pos`.
    fn add_leading(&self, pos: BytePos, comment: Comment);
    /// Records a comment that trails the token at `pos`.
    fn add_trailing(&self, pos: BytePos, comment: Comment);
    /// Removes and returns the leading comments at `pos`, if any.
    fn take_leading(&self, pos: BytePos) -> Option<Vec<Comment>>;
    /// Removes and returns the trailing comments at `pos`, if any.
    fn take_trailing(&self, pos: BytePos) -> Option<Vec<Comment>>;
    /// Whether any leading comment is recorded at `pos`.
    fn has_leading(&self, pos: BytePos) -> bool;
    /// Whether any trailing comment is recorded at `pos`.
    fn has_trailing(&self, pos: BytePos) -> bool;
}

type CommentMap = Rc<RefCell<FxHashMap<BytePos, Vec<Comment>>>>;

/// The standard, single-threaded comment table. Cheap to clone (shares storage).
#[derive(Clone, Default, Debug)]
pub struct SingleThreadedComments {
    leading: CommentMap,
    trailing: CommentMap,
}

impl SingleThreadedComments {
    /// An empty table.
    #[must_use]
    pub fn new() -> SingleThreadedComments {
        SingleThreadedComments::default()
    }

    /// Total number of recorded comments (leading + trailing).
    #[must_use]
    pub fn len(&self) -> usize {
        let lead: usize = self.leading.borrow().values().map(Vec::len).sum();
        let trail: usize = self.trailing.borrow().values().map(Vec::len).sum();
        lead + trail
    }

    /// Whether the table holds no comments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.leading.borrow().is_empty() && self.trailing.borrow().is_empty()
    }
}

impl Comments for SingleThreadedComments {
    fn add_leading(&self, pos: BytePos, comment: Comment) {
        self.leading.borrow_mut().entry(pos).or_default().push(comment);
    }

    fn add_trailing(&self, pos: BytePos, comment: Comment) {
        self.trailing.borrow_mut().entry(pos).or_default().push(comment);
    }

    fn take_leading(&self, pos: BytePos) -> Option<Vec<Comment>> {
        self.leading.borrow_mut().remove(&pos)
    }

    fn take_trailing(&self, pos: BytePos) -> Option<Vec<Comment>> {
        self.trailing.borrow_mut().remove(&pos)
    }

    fn has_leading(&self, pos: BytePos) -> bool {
        self.leading.borrow().contains_key(&pos)
    }

    fn has_trailing(&self, pos: BytePos) -> bool {
        self.trailing.borrow().contains_key(&pos)
    }
}

/// A comment table that discards everything — for when comments are irrelevant.
#[derive(Clone, Copy, Default, Debug)]
pub struct NoopComments;

impl Comments for NoopComments {
    fn add_leading(&self, _pos: BytePos, _comment: Comment) {}
    fn add_trailing(&self, _pos: BytePos, _comment: Comment) {}
    fn take_leading(&self, _pos: BytePos) -> Option<Vec<Comment>> {
        None
    }
    fn take_trailing(&self, _pos: BytePos) -> Option<Vec<Comment>> {
        None
    }
    fn has_leading(&self, _pos: BytePos) -> bool {
        false
    }
    fn has_trailing(&self, _pos: BytePos) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::DUMMY_SP;

    fn comment(text: &str) -> Comment {
        Comment {
            kind: CommentKind::Line,
            doc: DocStyle::None,
            placement: CommentPlacement::Leading,
            text: Atom::new(text),
            span: DUMMY_SP,
        }
    }

    #[test]
    fn records_and_drains_leading() {
        let c = SingleThreadedComments::new();
        let pos = BytePos(10);
        c.add_leading(pos, comment("a"));
        c.add_leading(pos, comment("b"));
        assert!(c.has_leading(pos));
        let taken = c.take_leading(pos).unwrap_or_default();
        assert_eq!(taken.len(), 2);
        // Draining removes the entry.
        assert!(!c.has_leading(pos));
        assert!(c.is_empty());
    }

    #[test]
    fn shared_clone_sees_same_storage() {
        let c = SingleThreadedComments::new();
        let shared = c.clone();
        c.add_trailing(BytePos(1), comment("x"));
        assert!(shared.has_trailing(BytePos(1)));
    }

    #[test]
    fn noop_discards() {
        let n = NoopComments;
        n.add_leading(BytePos(0), comment("ignored"));
        assert!(!n.has_leading(BytePos(0)));
        assert!(n.take_leading(BytePos(0)).is_none());
    }
}
