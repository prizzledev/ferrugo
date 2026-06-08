//! Lexer tokens.
//!
//! These are the lexer's own flat tokens. They are deliberately independent of
//! `ferrugo_ast`: identifiers and literals carry an interned [`Atom`], and the parser is
//! the crate that maps these into AST nodes and the AST macro-token model.

use ferrugo_common::{Atom, Span};

/// A lexed token: a kind plus its source span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    /// Creates a token.
    #[must_use]
    pub fn new(kind: TokenKind, span: Span) -> Token {
        Token { kind, span }
    }

    /// Whether this token's kind equals `kind`.
    #[must_use]
    pub fn is(&self, kind: &TokenKind) -> bool {
        &self.kind == kind
    }
}

/// What flavour of literal a [`TokenKind::Literal`] is, at the lexical level. (`true`/
/// `false` are lexed as identifiers; the parser turns them into boolean literals.)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LitKind {
    Int,
    Float,
    Str,
    Char,
    Byte,
    ByteStr,
    CStr,
    /// A malformed literal the lexer recovered from.
    Err,
}

/// A literal token's payload: its lexical kind, raw symbol, and optional type suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lit {
    pub kind: LitKind,
    /// The literal's raw text (string/char content without delimiters), interned.
    pub symbol: Atom,
    /// A type suffix such as the `i32` in `0i32`, if present.
    pub suffix: Option<Atom>,
}

/// The kind of a lexed token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    /// An identifier or keyword (the parser distinguishes keywords by their [`Atom`]).
    Ident(Atom),
    /// A raw identifier `r#name`; the [`Atom`] is the name without the `r#`.
    RawIdent(Atom),
    /// A lifetime or loop label `'name`; the [`Atom`] excludes the leading `'`.
    Lifetime(Atom),
    /// A literal.
    Literal(Lit),

    // One-character punctuation.
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `^`
    Caret,
    /// `!`
    Not,
    /// `&`
    And,
    /// `|`
    Or,
    /// `=`
    Eq,
    /// `<`
    Lt,
    /// `>`
    Gt,
    /// `.`
    Dot,
    /// `,`
    Comma,
    /// `;`
    Semi,
    /// `:`
    Colon,
    /// `#`
    Pound,
    /// `$`
    Dollar,
    /// `?`
    Question,
    /// `@`
    At,
    /// `~`
    Tilde,

    // Multi-character punctuation.
    /// `&&`
    AndAnd,
    /// `||`
    OrOr,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `==`
    EqEq,
    /// `!=`
    Ne,
    /// `<=`
    Le,
    /// `>=`
    Ge,
    /// `->`
    RArrow,
    /// `=>`
    FatArrow,
    /// `::`
    PathSep,
    /// `..`
    DotDot,
    /// `..=`
    DotDotEq,
    /// `...`
    DotDotDot,
    /// `+=`
    PlusEq,
    /// `-=`
    MinusEq,
    /// `*=`
    StarEq,
    /// `/=`
    SlashEq,
    /// `%=`
    PercentEq,
    /// `^=`
    CaretEq,
    /// `&=`
    AndEq,
    /// `|=`
    OrEq,
    /// `<<=`
    ShlEq,
    /// `>>=`
    ShrEq,

    // Delimiters.
    /// `(`
    OpenParen,
    /// `)`
    CloseParen,
    /// `{`
    OpenBrace,
    /// `}`
    CloseBrace,
    /// `[`
    OpenBracket,
    /// `]`
    CloseBracket,

    /// End of input.
    Eof,
    /// A character that cannot begin any token; recovered from.
    Unknown(char),
}

impl TokenKind {
    /// A short human-readable description, for diagnostics.
    #[must_use]
    pub fn description(&self) -> &'static str {
        match self {
            TokenKind::Ident(_) => "identifier",
            TokenKind::RawIdent(_) => "raw identifier",
            TokenKind::Lifetime(_) => "lifetime",
            TokenKind::Literal(_) => "literal",
            TokenKind::Plus => "`+`",
            TokenKind::Minus => "`-`",
            TokenKind::Star => "`*`",
            TokenKind::Slash => "`/`",
            TokenKind::Percent => "`%`",
            TokenKind::Caret => "`^`",
            TokenKind::Not => "`!`",
            TokenKind::And => "`&`",
            TokenKind::Or => "`|`",
            TokenKind::Eq => "`=`",
            TokenKind::Lt => "`<`",
            TokenKind::Gt => "`>`",
            TokenKind::Dot => "`.`",
            TokenKind::Comma => "`,`",
            TokenKind::Semi => "`;`",
            TokenKind::Colon => "`:`",
            TokenKind::Pound => "`#`",
            TokenKind::Dollar => "`$`",
            TokenKind::Question => "`?`",
            TokenKind::At => "`@`",
            TokenKind::Tilde => "`~`",
            TokenKind::AndAnd => "`&&`",
            TokenKind::OrOr => "`||`",
            TokenKind::Shl => "`<<`",
            TokenKind::Shr => "`>>`",
            TokenKind::EqEq => "`==`",
            TokenKind::Ne => "`!=`",
            TokenKind::Le => "`<=`",
            TokenKind::Ge => "`>=`",
            TokenKind::RArrow => "`->`",
            TokenKind::FatArrow => "`=>`",
            TokenKind::PathSep => "`::`",
            TokenKind::DotDot => "`..`",
            TokenKind::DotDotEq => "`..=`",
            TokenKind::DotDotDot => "`...`",
            TokenKind::PlusEq => "`+=`",
            TokenKind::MinusEq => "`-=`",
            TokenKind::StarEq => "`*=`",
            TokenKind::SlashEq => "`/=`",
            TokenKind::PercentEq => "`%=`",
            TokenKind::CaretEq => "`^=`",
            TokenKind::AndEq => "`&=`",
            TokenKind::OrEq => "`|=`",
            TokenKind::ShlEq => "`<<=`",
            TokenKind::ShrEq => "`>>=`",
            TokenKind::OpenParen => "`(`",
            TokenKind::CloseParen => "`)`",
            TokenKind::OpenBrace => "`{`",
            TokenKind::CloseBrace => "`}`",
            TokenKind::OpenBracket => "`[`",
            TokenKind::CloseBracket => "`]`",
            TokenKind::Eof => "end of input",
            TokenKind::Unknown(_) => "unknown token",
        }
    }
}
