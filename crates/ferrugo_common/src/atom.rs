//! [`Atom`] — an interned, cheaply-copyable string handle used for every identifier,
//! keyword, lifetime, and literal symbol in the AST.
//!
//! # Design
//!
//! `Atom` wraps a `&'static str` that points into a process-global, append-only
//! interner. Interning deduplicates, so two atoms with equal text share the *same*
//! pointer. That buys us:
//!
//! * **O(1) equality and hashing** — compare/hash the pointer, not the bytes.
//! * **Lock-free [`as_str`](Atom::as_str)** — the `&'static str` is returned directly;
//!   only [`Atom::new`] takes the interner lock.
//! * **`Copy` + `Send` + `Sync`** — an `Atom` is just a fat pointer to immortal data.
//!
//! Interned strings are leaked (never freed) for the life of the process. For a
//! compiler-shaped workload the set of distinct identifiers is bounded, so this is the
//! same trade-off `rustc`'s `Symbol` and swc's `Atom` make.
//!
//! This module is intentionally tiny and `unsafe`-free; the whole workspace can run
//! under `forbid(unsafe_code)`.

use core::fmt;
use core::hash::{Hash, Hasher};
use std::sync::{OnceLock, RwLock};

use rustc_hash::FxHashSet;

/// An interned string. See the [module docs](self).
#[derive(Clone, Copy)]
pub struct Atom(&'static str);

impl Atom {
    /// Interns `s`, returning a handle. Repeated calls with equal text return equal
    /// atoms that share storage.
    #[must_use]
    pub fn new(s: &str) -> Atom {
        Atom(intern(s))
    }

    /// Returns the string behind this atom. This is a pointer read — no locking, no
    /// allocation.
    #[inline]
    #[must_use]
    pub fn as_str(self) -> &'static str {
        self.0
    }

    /// The number of bytes in the interned string.
    #[inline]
    #[must_use]
    pub fn len(self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the interned string is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

impl PartialEq for Atom {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Interning guarantees equal text => identical pointer, so pointer identity is
        // a sound, fast equality. We also compare lengths as a belt-and-braces guard.
        core::ptr::eq(self.0.as_ptr(), other.0.as_ptr()) && self.0.len() == other.0.len()
    }
}

impl Eq for Atom {}

impl Hash for Atom {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0.as_ptr() as usize).hash(state);
        self.0.len().hash(state);
    }
}

impl PartialEq<str> for Atom {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for Atom {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl AsRef<str> for Atom {
    #[inline]
    fn as_ref(&self) -> &str {
        self.0
    }
}

impl core::ops::Deref for Atom {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.0
    }
}

impl From<&str> for Atom {
    fn from(s: &str) -> Atom {
        Atom::new(s)
    }
}

impl From<String> for Atom {
    fn from(s: String) -> Atom {
        Atom::new(&s)
    }
}

impl Default for Atom {
    fn default() -> Atom {
        Atom::new("")
    }
}

impl fmt::Debug for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Render like a string literal so AST `Debug` output reads naturally.
        write!(f, "{:?}", self.0)
    }
}

impl fmt::Display for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

fn interner() -> &'static RwLock<FxHashSet<&'static str>> {
    static INTERNER: OnceLock<RwLock<FxHashSet<&'static str>>> = OnceLock::new();
    INTERNER.get_or_init(|| RwLock::new(FxHashSet::default()))
}

fn intern(s: &str) -> &'static str {
    let lock = interner();

    // Fast path: already interned. A read lock lets concurrent lookups proceed.
    if let Ok(guard) = lock.read() {
        if let Some(found) = guard.get(s) {
            return found;
        }
    }

    // Slow path: insert under the write lock, re-checking in case of a race. We recover
    // from a poisoned lock rather than panicking, honouring the no-panic contract.
    let mut guard = lock.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(found) = guard.get(s) {
        return found;
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

/// Statically-known keywords, interned on first use.
///
/// Comparing an identifier's [`Atom`] against one of these is a pointer comparison, so
/// keyword checks in the lexer and parser stay in the fast path.
pub mod kw {
    use super::Atom;
    use std::sync::LazyLock;

    macro_rules! keywords {
        ($($name:ident => $text:literal),* $(,)?) => {
            $(
                #[doc = concat!("The `", $text, "` keyword.")]
                pub static $name: LazyLock<Atom> = LazyLock::new(|| Atom::new($text));
            )*

            /// Every keyword string, for eager pre-interning or membership tests.
            #[must_use]
            pub fn all() -> &'static [&'static str] {
                &[$($text),*]
            }
        };
    }

    keywords! {
        EMPTY => "",
        UNDERSCORE => "_",
        // Strict keywords.
        AS => "as", BREAK => "break", CONST => "const", CONTINUE => "continue",
        CRATE => "crate", ELSE => "else", ENUM => "enum", EXTERN => "extern",
        FALSE => "false", FN => "fn", FOR => "for", IF => "if", IMPL => "impl",
        IN => "in", LET => "let", LOOP => "loop", MATCH => "match", MOD => "mod",
        MOVE => "move", MUT => "mut", PUB => "pub", REF => "ref", RETURN => "return",
        SELF_VALUE => "self", SELF_TYPE => "Self", STATIC => "static", STRUCT => "struct",
        SUPER => "super", TRAIT => "trait", TRUE => "true", TYPE => "type",
        UNSAFE => "unsafe", USE => "use", WHERE => "where", WHILE => "while",
        // Edition 2018+ strict keywords.
        ASYNC => "async", AWAIT => "await", DYN => "dyn",
        // Reserved keywords.
        ABSTRACT => "abstract", BECOME => "become", BOX => "box", DO => "do",
        FINAL => "final", MACRO => "macro", OVERRIDE => "override", PRIV => "priv",
        TYPEOF => "typeof", UNSIZED => "unsized", VIRTUAL => "virtual", YIELD => "yield",
        // Weak/contextual keywords.
        UNION => "union", DEFAULT => "default", RAW => "raw", GEN => "gen",
        MACRO_RULES => "macro_rules", AUTO => "auto", YEET => "yeet",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_text_interns_to_same_pointer() {
        let a = Atom::new("hello");
        let b = Atom::new("hello");
        assert_eq!(a, b);
        assert!(core::ptr::eq(a.as_str().as_ptr(), b.as_str().as_ptr()));
    }

    #[test]
    fn distinct_text_is_unequal() {
        assert_ne!(Atom::new("foo"), Atom::new("bar"));
    }

    #[test]
    fn as_str_roundtrips() {
        assert_eq!(Atom::new("ferrugo").as_str(), "ferrugo");
        assert_eq!(Atom::new("ferrugo"), "ferrugo");
    }

    #[test]
    fn keyword_atoms_match_identifiers() {
        assert_eq!(Atom::new("fn"), *kw::FN);
        assert_ne!(Atom::new("fns"), *kw::FN);
    }

    #[test]
    fn atom_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Atom>();
    }

    #[test]
    fn atom_resolves_across_threads() {
        let a = Atom::new("crossthread");
        let handle = std::thread::spawn(move || a.as_str().to_owned());
        assert_eq!(handle.join().unwrap_or_default(), "crossthread");
    }
}
