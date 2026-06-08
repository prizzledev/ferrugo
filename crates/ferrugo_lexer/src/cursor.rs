//! A zero-copy character cursor over a source string, tracking the global byte position.

use ferrugo_common::BytePos;

/// Sentinel returned by [`Cursor::first`]/[`Cursor::second`] at end of input. `\0` is not
/// valid in Rust source outside string literals, so it is safe to use as EOF.
pub(crate) const EOF: char = '\0';

/// A forward-only cursor over `&str`, advancing by whole `char`s.
pub(crate) struct Cursor<'a> {
    rest: &'a str,
    pos: u32,
}

impl<'a> Cursor<'a> {
    /// Creates a cursor whose first byte is at global position `start`.
    pub(crate) fn new(src: &'a str, start: BytePos) -> Cursor<'a> {
        Cursor { rest: src, pos: start.0 }
    }

    /// The current global byte position.
    pub(crate) fn pos(&self) -> BytePos {
        BytePos(self.pos)
    }

    /// The next character without consuming it, or [`EOF`].
    pub(crate) fn first(&self) -> char {
        self.rest.chars().next().unwrap_or(EOF)
    }

    /// The character after next without consuming it, or [`EOF`].
    pub(crate) fn second(&self) -> char {
        let mut chars = self.rest.chars();
        chars.next();
        chars.next().unwrap_or(EOF)
    }

    /// The third character without consuming it, or [`EOF`].
    pub(crate) fn third(&self) -> char {
        let mut chars = self.rest.chars();
        chars.next();
        chars.next();
        chars.next().unwrap_or(EOF)
    }

    /// Whether the cursor is at end of input.
    pub(crate) fn is_eof(&self) -> bool {
        self.rest.is_empty()
    }

    /// The not-yet-consumed source, for variable-length lookahead (e.g. raw-string
    /// closing delimiters).
    pub(crate) fn as_str(&self) -> &'a str {
        self.rest
    }

    /// Consumes and returns the next character, if any.
    pub(crate) fn bump(&mut self) -> Option<char> {
        let c = self.rest.chars().next()?;
        let len = c.len_utf8();
        self.rest = &self.rest[len..];
        self.pos = self.pos.saturating_add(len as u32);
        Some(c)
    }

    /// Consumes the next character if it equals `c`, reporting whether it did.
    pub(crate) fn eat(&mut self, c: char) -> bool {
        if self.first() == c {
            self.bump();
            true
        } else {
            false
        }
    }

    /// Consumes characters while `pred` holds.
    pub(crate) fn eat_while(&mut self, mut pred: impl FnMut(char) -> bool) {
        while !self.is_eof() && pred(self.first()) {
            self.bump();
        }
    }
}
