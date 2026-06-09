//! # ferrugo_lexer
//!
//! A from-scratch tokenizer for Rust source. It depends only on [`ferrugo_common`]: it
//! produces flat [`Token`]s carrying interned [`Atom`](ferrugo_common::Atom)s and fills a
//! [`Comments`](ferrugo_common::Comments) side-table; the parser is the crate that turns
//! these into AST nodes.
//!
//! Lexing never panics on malformed input — unterminated strings/comments and stray
//! characters are reported to the [`DiagnosticSink`](ferrugo_common::DiagnosticSink) and
//! recovered from.
//!
//! ```
//! let result = ferrugo_lexer::lex("let x = 1 + 2;");
//! assert!(result.diagnostics.is_empty());
//! assert!(matches!(result.tokens.first().map(|t| &t.kind),
//!     Some(ferrugo_lexer::TokenKind::Ident(a)) if a == "let"));
//! ```
//!
//! This is the P1 subset (identifiers, keywords, numbers, simple strings/chars,
//! lifetimes, comments, and every operator). Raw/byte/C-string literals and reserved
//! prefixes are completed in the lexer-completeness phase.

mod cursor;
mod token;

use cursor::{Cursor, EOF};
use ferrugo_common::{
    Atom, BytePos, Comment, CommentKind, CommentPlacement, Comments, Diagnostic, DiagnosticSink, DocStyle,
    ErrorCode, Handler, NoopComments, SingleThreadedComments, Span,
};

pub use token::{Lit, LitKind, Token, TokenKind};

/// The result of the convenience [`lex`] entry point.
#[derive(Debug)]
pub struct LexResult {
    pub tokens: Vec<Token>,
    pub comments: SingleThreadedComments,
    pub diagnostics: Vec<Diagnostic>,
}

/// Tokenizes `src` as a standalone string, collecting comments and diagnostics.
#[must_use]
pub fn lex(src: &str) -> LexResult {
    let mut handler = Handler::new();
    let comments = SingleThreadedComments::new();
    let tokens = tokenize(src, BytePos(0), &mut handler, &comments);
    LexResult { tokens, comments, diagnostics: handler.into_diagnostics() }
}

/// Tokenizes `src` without recording comments (for callers that do not need them).
#[must_use]
pub fn tokenize_only(src: &str, start_pos: BytePos, sink: &mut dyn DiagnosticSink) -> Vec<Token> {
    tokenize(src, start_pos, sink, &NoopComments)
}

/// Tokenizes `src` whose first byte sits at `start_pos`, reporting recoverable problems
/// to `sink` and recording comments in `comments`.
///
/// The returned vector always ends with a [`TokenKind::Eof`] token.
#[must_use]
pub fn tokenize(
    src: &str,
    start_pos: BytePos,
    sink: &mut dyn DiagnosticSink,
    comments: &dyn Comments,
) -> Vec<Token> {
    let mut lexer = Lexer {
        cursor: Cursor::new(src, start_pos),
        src,
        base: start_pos.0,
        sink,
        comments,
        // Rust source averages a few bytes per token; pre-sizing avoids reallocations.
        tokens: Vec::with_capacity(src.len() / 4 + 16),
        pending_leading: Vec::new(),
        prev_hi: start_pos,
        // A comment before any token (or after a line break) is leading, not trailing.
        saw_newline: true,
    };
    lexer.run();
    lexer.tokens
}

struct Lexer<'a> {
    cursor: Cursor<'a>,
    src: &'a str,
    base: u32,
    sink: &'a mut dyn DiagnosticSink,
    comments: &'a dyn Comments,
    tokens: Vec<Token>,
    pending_leading: Vec<Comment>,
    /// The `hi` of the most recently pushed real token — the key a trailing comment attaches to.
    prev_hi: BytePos,
    /// Whether a line break has been seen since the last real token (so the next comment leads).
    saw_newline: bool,
}

impl Lexer<'_> {
    fn run(&mut self) {
        loop {
            let start = self.cursor.pos();
            if self.cursor.is_eof() {
                self.push(TokenKind::Eof, start);
                break;
            }
            let c = self.cursor.first();

            if is_whitespace(c) {
                self.cursor.eat_while(is_whitespace);
                if !self.saw_newline && self.text_between(start, self.cursor.pos()).contains(is_line_break) {
                    self.saw_newline = true;
                }
                continue;
            }
            if c == '/' && self.cursor.second() == '/' {
                self.line_comment(start);
                continue;
            }
            if c == '/' && self.cursor.second() == '*' {
                self.block_comment(start);
                continue;
            }

            let kind = if is_id_start(c) {
                self.ident(start)
            } else if c.is_ascii_digit() {
                self.number(start)
            } else if c == '"' {
                self.string(start)
            } else if c == '\'' {
                self.char_or_lifetime(start)
            } else {
                self.punct()
            };
            self.push(kind, start);
        }
    }

    fn push(&mut self, kind: TokenKind, start: BytePos) {
        if !self.pending_leading.is_empty() {
            for comment in self.pending_leading.drain(..) {
                self.comments.add_leading(start, comment);
            }
        }
        let hi = self.cursor.pos();
        self.tokens.push(Token::new(kind, Span::new(start, hi)));
        self.prev_hi = hi;
        self.saw_newline = false;
    }

    /// Files a comment as leading on the next token, or — when it sits on the same line as
    /// the preceding token — as trailing on that token.
    fn record_comment(&mut self, mut comment: Comment) {
        if self.saw_newline {
            comment.placement = CommentPlacement::Leading;
            self.pending_leading.push(comment);
        } else {
            comment.placement = CommentPlacement::Trailing;
            self.comments.add_trailing(self.prev_hi, comment);
        }
    }

    fn text_between(&self, lo: BytePos, hi: BytePos) -> &str {
        let a = lo.0.saturating_sub(self.base) as usize;
        let b = hi.0.saturating_sub(self.base) as usize;
        self.src.get(a..b).unwrap_or("")
    }

    fn atom_between(&self, lo: BytePos, hi: BytePos) -> Atom {
        Atom::new(self.text_between(lo, hi))
    }

    fn error(&mut self, span: Span, code: ErrorCode, message: &str) {
        self.sink.emit(Diagnostic::error(message.to_owned()).with_code(code).with_primary(span, ""));
    }

    fn ident(&mut self, start: BytePos) -> TokenKind {
        let c0 = self.cursor.first();
        // Prefixed string/char literals (`b'…'`, `r"…"`, `br#"…"#`, `c"…"`, …) must be
        // recognised before falling through to ordinary identifiers.
        if let Some(kind) = self.try_prefixed_literal(start, c0) {
            return kind;
        }
        // Raw identifier: `r#name`.
        if c0 == 'r' && self.cursor.second() == '#' && is_id_start(self.cursor.third()) {
            self.cursor.bump(); // r
            self.cursor.bump(); // #
            let name_start = self.cursor.pos();
            self.cursor.bump();
            self.cursor.eat_while(is_id_continue);
            return TokenKind::RawIdent(self.atom_between(name_start, self.cursor.pos()));
        }
        self.cursor.bump();
        self.cursor.eat_while(is_id_continue);
        TokenKind::Ident(self.atom_between(start, self.cursor.pos()))
    }

    /// Recognises the prefixed literal forms `r"…"`, `b'…'`, `b"…"`, `c"…"` and their raw
    /// variants `br"…"`/`cr"…"` (with any number of hashes). Returns `None` for ordinary
    /// identifiers that merely begin with `r`/`b`/`c` (e.g. `bool`, `crate`, `return`).
    fn try_prefixed_literal(&mut self, start: BytePos, c0: char) -> Option<TokenKind> {
        let rest = self.cursor.as_str();
        match c0 {
            // `r"…"` / `r#"…"#` (any number of hashes), but not the raw identifier `r#name`.
            'r' if raw_string_follows(rest.get(1..).unwrap_or("")) => {
                self.cursor.bump(); // r
                Some(self.raw_string(start, LitKind::Str))
            }
            'b' => match self.cursor.second() {
                '\'' => {
                    self.cursor.bump(); // b
                    Some(self.scan_char_like(start, LitKind::Byte))
                }
                '"' => {
                    self.cursor.bump(); // b
                    Some(self.scan_string_like(start, LitKind::ByteStr))
                }
                'r' if raw_string_follows(rest.get(2..).unwrap_or("")) => {
                    self.cursor.bump(); // b
                    self.cursor.bump(); // r
                    Some(self.raw_string(start, LitKind::ByteStr))
                }
                _ => None,
            },
            'c' => match self.cursor.second() {
                '"' => {
                    self.cursor.bump(); // c
                    Some(self.scan_string_like(start, LitKind::CStr))
                }
                'r' if raw_string_follows(rest.get(2..).unwrap_or("")) => {
                    self.cursor.bump(); // c
                    self.cursor.bump(); // r
                    Some(self.raw_string(start, LitKind::CStr))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn number(&mut self, start: BytePos) -> TokenKind {
        let mut kind = LitKind::Int;
        let first = self.cursor.bump().unwrap_or('0');
        if first == '0' && matches!(self.cursor.first(), 'x' | 'o' | 'b') {
            match self.cursor.bump() {
                Some('x') => self.cursor.eat_while(|c| c.is_ascii_hexdigit() || c == '_'),
                Some('o') => self.cursor.eat_while(|c| ('0'..='7').contains(&c) || c == '_'),
                _ => self.cursor.eat_while(|c| matches!(c, '0' | '1' | '_')),
            }
        } else {
            self.cursor.eat_while(|c| c.is_ascii_digit() || c == '_');
            self.maybe_fraction(&mut kind);
        }
        let body_end = self.cursor.pos();

        let suffix = if is_id_start(self.cursor.first()) {
            let suffix_start = self.cursor.pos();
            self.cursor.bump();
            self.cursor.eat_while(is_id_continue);
            Some(self.atom_between(suffix_start, self.cursor.pos()))
        } else {
            None
        };

        TokenKind::Literal(Lit { kind, symbol: self.atom_between(start, body_end), suffix })
    }

    fn maybe_fraction(&mut self, kind: &mut LitKind) {
        if self.cursor.first() == '.' && self.cursor.second().is_ascii_digit() {
            *kind = LitKind::Float;
            self.cursor.bump();
            self.cursor.eat_while(|c| c.is_ascii_digit() || c == '_');
            self.maybe_exponent(kind);
        } else if self.cursor.first() == '.'
            && self.cursor.second() != '.'
            && !is_id_start(self.cursor.second())
        {
            // Trailing-dot float like `1.`, but not `1..`, `1.0`, or `1.method()`.
            *kind = LitKind::Float;
            self.cursor.bump();
        } else {
            self.maybe_exponent(kind);
        }
    }

    fn maybe_exponent(&mut self, kind: &mut LitKind) {
        if matches!(self.cursor.first(), 'e' | 'E') {
            let next = self.cursor.second();
            let signed_digit = matches!(next, '+' | '-') && self.cursor.third().is_ascii_digit();
            if next.is_ascii_digit() || signed_digit {
                *kind = LitKind::Float;
                self.cursor.bump(); // e/E
                if matches!(self.cursor.first(), '+' | '-') {
                    self.cursor.bump();
                }
                self.cursor.eat_while(|c| c.is_ascii_digit() || c == '_');
            }
        }
    }

    fn string(&mut self, start: BytePos) -> TokenKind {
        self.scan_string_like(start, LitKind::Str)
    }

    fn char_or_lifetime(&mut self, start: BytePos) -> TokenKind {
        // `'name` is a lifetime/label unless it is a single-char char literal `'x'`.
        if is_id_start(self.cursor.second()) && self.cursor.third() != '\'' {
            self.cursor.bump(); // '
            let name_start = self.cursor.pos();
            self.cursor.eat_while(is_id_continue);
            return TokenKind::Lifetime(self.atom_between(name_start, self.cursor.pos()));
        }
        self.scan_char_like(start, LitKind::Char)
    }

    /// Scans a `quote`-delimited literal body with `\`-escapes, assuming the opening
    /// delimiter is the current character. Returns the interned content and whether the
    /// closing delimiter was found.
    fn scan_quoted(&mut self, quote: char) -> (Atom, bool) {
        self.cursor.bump(); // opening delimiter
        let content_start = self.cursor.pos();
        let mut content_end = content_start;
        let mut terminated = false;
        while !self.cursor.is_eof() {
            let c = self.cursor.first();
            if c == quote {
                content_end = self.cursor.pos();
                self.cursor.bump();
                terminated = true;
                break;
            }
            match c {
                '\\' => {
                    self.cursor.bump();
                    self.cursor.bump(); // skip the escaped character
                }
                '\n' if quote == '\'' => break, // character literals do not span lines
                _ => {
                    self.cursor.bump();
                }
            }
        }
        if !terminated {
            content_end = self.cursor.pos();
        }
        (self.atom_between(content_start, content_end), terminated)
    }

    fn scan_string_like(&mut self, start: BytePos, kind: LitKind) -> TokenKind {
        let (symbol, terminated) = self.scan_quoted('"');
        if !terminated {
            self.error(Span::new(start, self.cursor.pos()), ErrorCode::UNTERMINATED, "unterminated string literal");
        }
        let suffix = self.lex_suffix();
        TokenKind::Literal(Lit { kind: if terminated { kind } else { LitKind::Err }, symbol, suffix })
    }

    fn scan_char_like(&mut self, start: BytePos, kind: LitKind) -> TokenKind {
        let (symbol, terminated) = self.scan_quoted('\'');
        if !terminated {
            self.error(Span::new(start, self.cursor.pos()), ErrorCode::UNTERMINATED, "unterminated character literal");
        }
        let suffix = self.lex_suffix();
        TokenKind::Literal(Lit { kind: if terminated { kind } else { LitKind::Err }, symbol, suffix })
    }

    /// Scans a raw string `r"…"` / `r#"…"#` (the `r` and any `b`/`c` prefix already
    /// consumed). Counts opening hashes and scans until a matching `"###…` is found.
    fn raw_string(&mut self, start: BytePos, kind: LitKind) -> TokenKind {
        let mut hashes = 0usize;
        while self.cursor.first() == '#' {
            self.cursor.bump();
            hashes += 1;
        }
        if !self.cursor.eat('"') {
            self.error(Span::new(start, self.cursor.pos()), ErrorCode::INVALID_LITERAL, "malformed raw string literal");
            return TokenKind::Literal(Lit { kind: LitKind::Err, symbol: Atom::new(""), suffix: None });
        }
        let content_start = self.cursor.pos();
        let mut close = String::with_capacity(hashes + 1);
        close.push('"');
        for _ in 0..hashes {
            close.push('#');
        }
        let mut content_end = content_start;
        let mut terminated = false;
        while !self.cursor.is_eof() {
            if self.cursor.as_str().starts_with(&close) {
                content_end = self.cursor.pos();
                for _ in 0..close.len() {
                    self.cursor.bump();
                }
                terminated = true;
                break;
            }
            self.cursor.bump();
        }
        if !terminated {
            content_end = self.cursor.pos();
            self.error(Span::new(start, content_end), ErrorCode::UNTERMINATED, "unterminated raw string literal");
        }
        let symbol = self.atom_between(content_start, content_end);
        let suffix = self.lex_suffix();
        TokenKind::Literal(Lit { kind: if terminated { kind } else { LitKind::Err }, symbol, suffix })
    }

    fn lex_suffix(&mut self) -> Option<Atom> {
        if is_id_start(self.cursor.first()) {
            let start = self.cursor.pos();
            self.cursor.bump();
            self.cursor.eat_while(is_id_continue);
            Some(self.atom_between(start, self.cursor.pos()))
        } else {
            None
        }
    }

    /// Returns `with_eq` if the next character is `=` (consuming it), else `without`. Used
    /// to glue compound-assignment operators like `+=` and `<<=`.
    fn glue_eq(&mut self, with_eq: TokenKind, without: TokenKind) -> TokenKind {
        if self.cursor.eat('=') { with_eq } else { without }
    }

    fn punct(&mut self) -> TokenKind {
        let c = self.cursor.bump().unwrap_or(EOF);
        match c {
            '+' => self.glue_eq(TokenKind::PlusEq, TokenKind::Plus),
            '-' => {
                if self.cursor.eat('>') {
                    TokenKind::RArrow
                } else {
                    self.glue_eq(TokenKind::MinusEq, TokenKind::Minus)
                }
            }
            '*' => self.glue_eq(TokenKind::StarEq, TokenKind::Star),
            '/' => self.glue_eq(TokenKind::SlashEq, TokenKind::Slash),
            '%' => self.glue_eq(TokenKind::PercentEq, TokenKind::Percent),
            '^' => self.glue_eq(TokenKind::CaretEq, TokenKind::Caret),
            '!' => {
                if self.cursor.eat('=') {
                    TokenKind::Ne
                } else {
                    TokenKind::Not
                }
            }
            '&' => {
                if self.cursor.eat('&') {
                    TokenKind::AndAnd
                } else {
                    self.glue_eq(TokenKind::AndEq, TokenKind::And)
                }
            }
            '|' => {
                if self.cursor.eat('|') {
                    TokenKind::OrOr
                } else {
                    self.glue_eq(TokenKind::OrEq, TokenKind::Or)
                }
            }
            '=' => {
                if self.cursor.eat('=') {
                    TokenKind::EqEq
                } else if self.cursor.eat('>') {
                    TokenKind::FatArrow
                } else {
                    TokenKind::Eq
                }
            }
            '<' => {
                if self.cursor.eat('=') {
                    TokenKind::Le
                } else if self.cursor.eat('<') {
                    self.glue_eq(TokenKind::ShlEq, TokenKind::Shl)
                } else {
                    TokenKind::Lt
                }
            }
            '>' => {
                if self.cursor.eat('=') {
                    TokenKind::Ge
                } else if self.cursor.eat('>') {
                    self.glue_eq(TokenKind::ShrEq, TokenKind::Shr)
                } else {
                    TokenKind::Gt
                }
            }
            '.' => {
                if self.cursor.eat('.') {
                    if self.cursor.eat('=') {
                        TokenKind::DotDotEq
                    } else if self.cursor.eat('.') {
                        TokenKind::DotDotDot
                    } else {
                        TokenKind::DotDot
                    }
                } else {
                    TokenKind::Dot
                }
            }
            ',' => TokenKind::Comma,
            ';' => TokenKind::Semi,
            ':' => {
                if self.cursor.eat(':') {
                    TokenKind::PathSep
                } else {
                    TokenKind::Colon
                }
            }
            '#' => TokenKind::Pound,
            '$' => TokenKind::Dollar,
            '?' => TokenKind::Question,
            '@' => TokenKind::At,
            '~' => TokenKind::Tilde,
            '(' => TokenKind::OpenParen,
            ')' => TokenKind::CloseParen,
            '{' => TokenKind::OpenBrace,
            '}' => TokenKind::CloseBrace,
            '[' => TokenKind::OpenBracket,
            ']' => TokenKind::CloseBracket,
            other => TokenKind::Unknown(other),
        }
    }

    fn line_comment(&mut self, start: BytePos) {
        self.cursor.bump();
        self.cursor.bump(); // //
        let doc = if self.cursor.first() == '/' && self.cursor.second() != '/' {
            self.cursor.bump();
            DocStyle::Outer
        } else if self.cursor.first() == '!' {
            self.cursor.bump();
            DocStyle::Inner
        } else {
            DocStyle::None
        };
        let content_start = self.cursor.pos();
        self.cursor.eat_while(|c| c != '\n');
        let text = self.atom_between(content_start, self.cursor.pos());
        let span = Span::new(start, self.cursor.pos());
        self.record_comment(Comment {
            kind: CommentKind::Line,
            doc,
            placement: CommentPlacement::Leading,
            text,
            span,
        });
    }

    fn block_comment(&mut self, start: BytePos) {
        self.cursor.bump();
        self.cursor.bump(); // /*
        let doc = if self.cursor.first() == '*' && !matches!(self.cursor.second(), '*' | '/') {
            self.cursor.bump();
            DocStyle::Outer
        } else if self.cursor.first() == '!' {
            self.cursor.bump();
            DocStyle::Inner
        } else {
            DocStyle::None
        };
        let content_start = self.cursor.pos();
        let mut content_end = content_start;
        let mut depth = 1u32;
        while !self.cursor.is_eof() {
            match (self.cursor.first(), self.cursor.second()) {
                ('/', '*') => {
                    self.cursor.bump();
                    self.cursor.bump();
                    depth += 1;
                }
                ('*', '/') => {
                    content_end = self.cursor.pos();
                    self.cursor.bump();
                    self.cursor.bump();
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {
                    self.cursor.bump();
                }
            }
        }
        if depth != 0 {
            content_end = self.cursor.pos();
            self.error(Span::new(start, content_end), ErrorCode::UNTERMINATED, "unterminated block comment");
        }
        let text = self.atom_between(content_start, content_end);
        let span = Span::new(start, self.cursor.pos());
        self.record_comment(Comment {
            kind: CommentKind::Block,
            doc,
            placement: CommentPlacement::Leading,
            text,
            span,
        });
    }
}

/// Whether `c` is a line terminator (LF/CR plus the Unicode VT, FF, NEL, LS, PS forms),
/// any of which separates a trailing comment from the next line's leading comment.
fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn is_whitespace(c: char) -> bool {
    // The Rust lexer's whitespace set, plus a fast ASCII path.
    matches!(
        c,
        '\u{0009}' | '\u{000A}' | '\u{000B}' | '\u{000C}' | '\u{000D}' | '\u{0020}'
            | '\u{0085}' | '\u{200E}' | '\u{200F}' | '\u{2028}' | '\u{2029}'
    )
}

/// Whether `s` (the source immediately after a raw-string prefix like `r`/`br`/`cr`)
/// begins a raw string: zero or more `#` followed by a `"`.
fn raw_string_follows(s: &str) -> bool {
    let after_hashes = s.trim_start_matches('#');
    after_hashes.starts_with('"')
}

fn is_id_start(c: char) -> bool {
    c == '_' || c.is_ascii_alphabetic() || (!c.is_ascii() && unicode_ident::is_xid_start(c))
}

fn is_id_continue(c: char) -> bool {
    c == '_' || c.is_ascii_alphanumeric() || (!c.is_ascii() && unicode_ident::is_xid_continue(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<TokenKind> {
        lex(src).tokens.into_iter().map(|t| t.kind).collect()
    }

    #[test]
    fn lexes_let_binding() {
        let k = kinds("let x = 1 + 2;");
        assert_eq!(k.first(), Some(&TokenKind::Ident(Atom::new("let"))));
        assert!(k.contains(&TokenKind::Eq));
        assert!(k.contains(&TokenKind::Plus));
        assert!(k.contains(&TokenKind::Semi));
        assert_eq!(k.last(), Some(&TokenKind::Eof));
    }

    #[test]
    fn lexes_the_mvp_demo() {
        let src = "fn add(a: i32, b: i32) -> i32 { a + b }";
        let k = kinds(src);
        assert_eq!(k.first(), Some(&TokenKind::Ident(Atom::new("fn"))));
        assert!(k.contains(&TokenKind::RArrow));
        assert!(k.contains(&TokenKind::OpenBrace));
        assert!(k.contains(&TokenKind::Colon));
    }

    #[test]
    fn distinguishes_multi_char_operators() {
        assert_eq!(kinds("== => :: -> .. ..="), vec![
            TokenKind::EqEq,
            TokenKind::FatArrow,
            TokenKind::PathSep,
            TokenKind::RArrow,
            TokenKind::DotDot,
            TokenKind::DotDotEq,
            TokenKind::Eof,
        ]);
    }

    #[test]
    fn lexes_numbers() {
        let k = kinds("0 42 0xFF 1.5 1.0e3 7u8");
        let lits: Vec<_> = k.iter().filter_map(|t| match t {
            TokenKind::Literal(l) => Some((l.kind, l.symbol.as_str(), l.suffix.map(|s| s.as_str()))),
            _ => None,
        }).collect();
        assert_eq!(lits[0], (LitKind::Int, "0", None));
        assert_eq!(lits[2], (LitKind::Int, "0xFF", None));
        assert_eq!(lits[3], (LitKind::Float, "1.5", None));
        assert_eq!(lits[4], (LitKind::Float, "1.0e3", None));
        assert_eq!(lits[5], (LitKind::Int, "7", Some("u8")));
    }

    #[test]
    fn distinguishes_char_from_lifetime() {
        assert_eq!(kinds("'a'"), vec![
            TokenKind::Literal(Lit { kind: LitKind::Char, symbol: Atom::new("a"), suffix: None }),
            TokenKind::Eof,
        ]);
        assert_eq!(kinds("'static"), vec![TokenKind::Lifetime(Atom::new("static")), TokenKind::Eof]);
    }

    #[test]
    fn records_doc_and_line_comments() {
        let result = lex("/// docs\nfn f() {}");
        assert_eq!(result.diagnostics.len(), 0);
        // The doc comment is recorded as leading on the `fn` token, not emitted as a token.
        assert!(!result.tokens.iter().any(|t| matches!(t.kind, TokenKind::Slash)));
        assert!(!result.comments.is_empty());
    }

    #[test]
    fn nested_block_comments() {
        let result = lex("/* outer /* inner */ still */ x");
        assert_eq!(result.diagnostics.len(), 0);
        assert_eq!(result.tokens.first().map(|t| &t.kind), Some(&TokenKind::Ident(Atom::new("x"))));
    }

    #[test]
    fn unterminated_string_recovers_with_diagnostic() {
        let result = lex("\"oops");
        assert_eq!(result.diagnostics.len(), 1);
        assert!(matches!(result.tokens.first().map(|t| &t.kind), Some(TokenKind::Literal(l)) if l.kind == LitKind::Err));
    }

    fn one_lit(src: &str) -> Lit {
        let result = lex(src);
        assert!(result.diagnostics.is_empty(), "unexpected diagnostics for {src:?}: {:?}", result.diagnostics);
        match result.tokens.into_iter().next().map(|t| t.kind) {
            Some(TokenKind::Literal(l)) => l,
            other => panic!("expected a literal for {src:?}, got {other:?}"),
        }
    }

    #[test]
    fn raw_strings_with_hashes() {
        assert_eq!(one_lit("r\"raw\""), Lit { kind: LitKind::Str, symbol: Atom::new("raw"), suffix: None });
        // The inner `"# ` does not close `r##"…"##`.
        let l = one_lit("r##\"a \"# b\"##");
        assert_eq!(l.kind, LitKind::Str);
        assert_eq!(l.symbol, "a \"# b");
    }

    #[test]
    fn byte_and_c_string_prefixes() {
        assert_eq!(one_lit("b'x'").kind, LitKind::Byte);
        assert_eq!(one_lit("b\"bytes\""), Lit { kind: LitKind::ByteStr, symbol: Atom::new("bytes"), suffix: None });
        assert_eq!(one_lit("c\"cstr\"").kind, LitKind::CStr);
        assert_eq!(one_lit("br#\"raw bytes\"#").kind, LitKind::ByteStr);
        assert_eq!(one_lit("cr\"raw c\"").kind, LitKind::CStr);
    }

    #[test]
    fn prefix_letters_still_lex_as_identifiers() {
        // `b`, `c`, `r`-initial words that are not literals stay identifiers.
        for word in ["bool", "crate", "return", "br", "cr", "b_var"] {
            let k = kinds(word);
            assert_eq!(k.first(), Some(&TokenKind::Ident(Atom::new(word))), "{word} should be an identifier");
        }
    }

    #[test]
    fn unterminated_raw_string_recovers() {
        let result = lex("r#\"never closed");
        assert_eq!(result.diagnostics.len(), 1);
        assert!(matches!(result.tokens.first().map(|t| &t.kind), Some(TokenKind::Literal(l)) if l.kind == LitKind::Err));
    }
}
