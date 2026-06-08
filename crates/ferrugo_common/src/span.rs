//! Byte positions and source spans — the coordinate system every AST node is
//! anchored to.
//!
//! # Span equality is deliberately *constant*
//!
//! [`Span`] implements `PartialEq`/`Eq`/`Hash` as no-ops: any two spans compare
//! equal and hash identically. This is intentional. It means a `#[derive(PartialEq)]`
//! on an AST node compares the node *structurally*, ignoring source positions — the
//! behaviour codemods and snapshot tests almost always want. When you genuinely need
//! to compare the positions, use [`span_eq`] or [`Span::exact_eq`].
//!
//! [`BytePos`] keeps ordinary, value-based ordering and equality because the source
//! map and the comment side-table key on it.

use core::fmt;
use core::hash::{Hash, Hasher};
use core::ops::{Add, Sub};

/// A byte offset into the global source space managed by a
/// [`SourceMap`](crate::source_map::SourceMap).
///
/// All files share one offset space, so a single `BytePos` unambiguously locates a
/// byte across the whole compilation. The space is capped at `u32::MAX` (4 GiB).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BytePos(pub u32);

impl BytePos {
    /// The first position in the source space.
    pub const ZERO: BytePos = BytePos(0);

    /// Returns the raw offset as a `usize` for slicing into source text.
    #[inline]
    #[must_use]
    pub const fn to_usize(self) -> usize {
        self.0 as usize
    }

    /// Builds a `BytePos` from a `usize`, saturating at `u32::MAX`.
    ///
    /// Saturation (rather than wrapping) keeps positions monotonic even if a caller
    /// exceeds the 4 GiB cap; the source map rejects oversized files up front so this
    /// is only a defensive backstop.
    #[inline]
    #[must_use]
    pub fn from_usize(n: usize) -> BytePos {
        BytePos(u32::try_from(n).unwrap_or(u32::MAX))
    }
}

impl fmt::Debug for BytePos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BytePos({})", self.0)
    }
}

impl Add<u32> for BytePos {
    type Output = BytePos;
    #[inline]
    fn add(self, rhs: u32) -> BytePos {
        BytePos(self.0.saturating_add(rhs))
    }
}

impl Sub<u32> for BytePos {
    type Output = BytePos;
    #[inline]
    fn sub(self, rhs: u32) -> BytePos {
        BytePos(self.0.saturating_sub(rhs))
    }
}

/// A half-open `[lo, hi)` range of bytes in the global source space.
///
/// `Span` is 8 bytes and `Copy`. See the [module docs](self) for why equality is
/// position-insensitive.
#[derive(Clone, Copy)]
pub struct Span {
    pub lo: BytePos,
    pub hi: BytePos,
}

/// The sentinel span for synthesized nodes that have no source location.
pub const DUMMY_SP: Span = Span { lo: BytePos(0), hi: BytePos(0) };

impl Span {
    /// Creates a span, normalising so that `lo <= hi`.
    #[inline]
    #[must_use]
    pub fn new(lo: BytePos, hi: BytePos) -> Span {
        if lo.0 <= hi.0 { Span { lo, hi } } else { Span { lo: hi, hi: lo } }
    }

    /// The dummy span. Equivalent to [`DUMMY_SP`].
    #[inline]
    #[must_use]
    pub const fn dummy() -> Span {
        DUMMY_SP
    }

    /// Returns `true` if this is the dummy span.
    #[inline]
    #[must_use]
    pub const fn is_dummy(self) -> bool {
        self.lo.0 == 0 && self.hi.0 == 0
    }

    /// Length of the span in bytes.
    #[inline]
    #[must_use]
    pub const fn len(self) -> u32 {
        self.hi.0.saturating_sub(self.lo.0)
    }

    /// Returns `true` if the span covers no bytes.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.lo.0 == self.hi.0
    }

    /// The smallest span covering both `self` and `other`.
    ///
    /// A dummy operand is ignored so that folding spans over a partially-synthesized
    /// tree never collapses real positions to zero.
    #[inline]
    #[must_use]
    pub fn to(self, other: Span) -> Span {
        match (self.is_dummy(), other.is_dummy()) {
            (true, _) => other,
            (_, true) => self,
            _ => Span { lo: BytePos(self.lo.0.min(other.lo.0)), hi: BytePos(self.hi.0.max(other.hi.0)) },
        }
    }

    /// The gap between the end of `self` and the start of `other`.
    #[inline]
    #[must_use]
    pub fn between(self, other: Span) -> Span {
        Span::new(self.hi, other.lo)
    }

    /// Returns `true` if `other` is fully contained within `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Span) -> bool {
        self.lo.0 <= other.lo.0 && other.hi.0 <= self.hi.0
    }

    /// Returns a copy with a new low bound.
    #[inline]
    #[must_use]
    pub fn with_lo(self, lo: BytePos) -> Span {
        Span::new(lo, self.hi)
    }

    /// Returns a copy with a new high bound.
    #[inline]
    #[must_use]
    pub fn with_hi(self, hi: BytePos) -> Span {
        Span::new(self.lo, hi)
    }

    /// Position-sensitive comparison: `true` only if both bounds match exactly.
    #[inline]
    #[must_use]
    pub const fn exact_eq(self, other: Span) -> bool {
        self.lo.0 == other.lo.0 && self.hi.0 == other.hi.0
    }
}

impl fmt::Debug for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.lo.0, self.hi.0)
    }
}

// Constant equality/hash — see the module docs. This makes derived structural
// equality on AST nodes ignore positions by default.
impl PartialEq for Span {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for Span {}
impl Hash for Span {
    #[inline]
    fn hash<H: Hasher>(&self, _state: &mut H) {}
}

/// Position-sensitive span comparison, as a free function for ergonomics.
#[inline]
#[must_use]
pub fn span_eq(a: Span, b: Span) -> bool {
    a.exact_eq(b)
}

/// Anything that occupies a [`Span`] of source.
pub trait Spanned {
    /// The source span of this value.
    fn span(&self) -> Span;
}

impl Spanned for Span {
    #[inline]
    fn span(&self) -> Span {
        *self
    }
}

impl<T: Spanned + ?Sized> Spanned for &T {
    #[inline]
    fn span(&self) -> Span {
        (**self).span()
    }
}

impl<T: Spanned + ?Sized> Spanned for Box<T> {
    #[inline]
    fn span(&self) -> Span {
        (**self).span()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_unions_bounds() {
        let a = Span::new(BytePos(3), BytePos(7));
        let b = Span::new(BytePos(10), BytePos(12));
        assert!(a.to(b).exact_eq(Span::new(BytePos(3), BytePos(12))));
    }

    #[test]
    fn to_ignores_dummy() {
        let a = Span::new(BytePos(3), BytePos(7));
        assert!(a.to(DUMMY_SP).exact_eq(a));
        assert!(DUMMY_SP.to(a).exact_eq(a));
    }

    #[test]
    fn new_normalises_order() {
        assert!(Span::new(BytePos(9), BytePos(2)).exact_eq(Span::new(BytePos(2), BytePos(9))));
    }

    #[test]
    fn equality_is_constant_but_exact_eq_is_not() {
        let a = Span::new(BytePos(1), BytePos(2));
        let b = Span::new(BytePos(100), BytePos(200));
        assert_eq!(a, b, "structural span equality must be constant");
        assert!(!a.exact_eq(b), "exact_eq must still distinguish positions");
    }

    #[test]
    fn contains_and_len() {
        let outer = Span::new(BytePos(0), BytePos(10));
        let inner = Span::new(BytePos(2), BytePos(5));
        assert!(outer.contains(inner));
        assert!(!inner.contains(outer));
        assert_eq!(inner.len(), 3);
    }
}
