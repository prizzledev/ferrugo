//! The recursive-descent + Pratt parser.
//!
//! The parser consumes a flat token slice and produces AST nodes, reporting recoverable
//! problems to a [`DiagnosticSink`] and never panicking. On an unexpected token it emits a
//! diagnostic and produces an `Err` recovery node (or skips to a synchronisation point),
//! so a single parse surfaces multiple errors. Every loop guarantees forward progress.

use ferrugo_ast::{
    Arm, AttrStyle, Attribute, BinOp, BinOpKind, BindingMode, Block, Closure, ClosureParam, ConstItem, Crate,
    EnumDef,
    Expr, ExprKind, ExternCrate, FieldDef, FieldExpr, FieldPat, Fn, ForeignMod, GenericArg, GenericArgs,
    GenericBound, GenericParam,
    GenericParamKind, Generics, Ident,
    ImplItem, Item, ItemKind, Lifetime, Lit, LitKind, Local, MacCall, MacDelim, MacroDef, ModItem, Param, Pat,
    PatKind, Path, PathSegment,
    QSelf, RangeLimits, SelfParam, StaticItem, Stmt, StmtKind, StructDef, TraitItem, Type, TypeAlias, TypeKind,
    UnOp,
    UnOpKind, UseTree, UseTreeKind, Variant, VariantData, Visibility, VisibilityKind, WhereBounded,
    WhereClause, WherePredicate,
};
use ferrugo_common::{Atom, BytePos, Diagnostic, DiagnosticSink, Edition, ErrorCode, Span, kw};
use ferrugo_lexer::{Lit as LexLit, LitKind as LexLitKind, Token, TokenKind as Tk};
use smallvec::SmallVec;

/// Whether a path is being parsed in type position (`Vec<T>`) or expression position
/// (`foo::<T>`, where generic arguments require the turbofish `::`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum PathStyle {
    Type,
    Expr,
}

/// The parser state: a token slice plus a cursor and the diagnostics sink.
pub struct Parser<'a> {
    tokens: &'a [Token],
    /// The original source, for capturing raw spans (e.g. macro argument tokens).
    src: &'a str,
    /// Global position of `src`'s first byte.
    base: u32,
    pos: usize,
    prev_hi: BytePos,
    edition: Edition,
    sink: &'a mut dyn DiagnosticSink,
    /// A synthetic token produced by splitting a glued `>>`/`>=` while closing generics.
    /// When set, it is the effective current token; the underlying real token is consumed
    /// only once this remainder is.
    pending: Option<Token>,
    /// When set, a `{` after a path is the start of a block (e.g. an `if` body), not a
    /// struct literal — the classic no-struct-literal-in-condition restriction.
    no_struct_literal: bool,
}

impl<'a> Parser<'a> {
    /// Creates a parser over `tokens` (which must end with [`Tk::Eof`]). `src` is the
    /// original source the tokens were lexed from, with its first byte at `base`.
    pub fn new(
        tokens: &'a [Token],
        src: &'a str,
        base: BytePos,
        edition: Edition,
        sink: &'a mut dyn DiagnosticSink,
    ) -> Parser<'a> {
        let prev_hi = tokens.first().map_or(BytePos(0), |t| t.span.lo);
        Parser {
            tokens,
            src,
            base: base.0,
            pos: 0,
            prev_hi,
            edition,
            sink,
            pending: None,
            no_struct_literal: false,
        }
    }

    fn text_between(&self, lo: BytePos, hi: BytePos) -> &str {
        let a = lo.0.saturating_sub(self.base) as usize;
        let b = hi.0.saturating_sub(self.base) as usize;
        self.src.get(a..b).unwrap_or("")
    }

    /// The edition this parser interprets source under.
    #[must_use]
    pub fn edition(&self) -> Edition {
        self.edition
    }

    // ---- token cursor ----------------------------------------------------------------

    fn cur(&self) -> &Token {
        if let Some(token) = &self.pending {
            return token;
        }
        // `pos` never advances past the final Eof token, so this never goes out of bounds.
        self.tokens.get(self.pos).or_else(|| self.tokens.last()).expect("token stream is non-empty")
    }

    fn lo(&self) -> BytePos {
        self.cur().span.lo
    }

    fn span_from(&self, lo: BytePos) -> Span {
        Span::new(lo, self.prev_hi)
    }

    /// Advances past the current token. Clone-free: most callers do not need the token.
    fn bump(&mut self) {
        if let Some(token) = self.pending.take() {
            // Consuming the remainder finishes the underlying split token, so advance past it.
            self.prev_hi = token.span.hi;
            if self.pos + 1 < self.tokens.len() {
                self.pos += 1;
            }
            return;
        }
        self.prev_hi = self.cur().span.hi;
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
    }

    /// Advances and returns the consumed token (cloned), for the rare caller that needs it.
    fn bump_with(&mut self) -> Token {
        let token = self.cur().clone();
        self.bump();
        token
    }

    /// Whether the current effective token begins with `>` (possibly glued as `>>`/`>=`/`>>=`).
    fn at_gt(&self) -> bool {
        matches!(self.cur().kind, Tk::Gt | Tk::Shr | Tk::Ge | Tk::ShrEq)
    }

    /// Consumes a single closing `>`, splitting a glued `>>`/`>=` if necessary.
    fn eat_gt(&mut self) -> bool {
        match self.cur().kind {
            Tk::Gt => {
                self.bump();
                true
            }
            Tk::Shr => {
                let span = self.cur().span;
                let mid = BytePos(span.lo.0.saturating_add(1));
                self.prev_hi = mid;
                self.pending = Some(Token { kind: Tk::Gt, span: Span::new(mid, span.hi) });
                true
            }
            Tk::Ge => {
                let span = self.cur().span;
                let mid = BytePos(span.lo.0.saturating_add(1));
                self.prev_hi = mid;
                self.pending = Some(Token { kind: Tk::Eq, span: Span::new(mid, span.hi) });
                true
            }
            Tk::ShrEq => {
                // `>>=` splits to `>` + `>=`.
                let span = self.cur().span;
                let mid = BytePos(span.lo.0.saturating_add(1));
                self.prev_hi = mid;
                self.pending = Some(Token { kind: Tk::Ge, span: Span::new(mid, span.hi) });
                true
            }
            _ => false,
        }
    }

    fn expect_gt(&mut self) -> bool {
        if self.eat_gt() {
            true
        } else {
            self.err_expected("`>`");
            false
        }
    }

    fn at_eof(&self) -> bool {
        matches!(self.cur().kind, Tk::Eof)
    }

    fn check(&self, kind: &Tk) -> bool {
        &self.cur().kind == kind
    }

    fn eat(&mut self, kind: &Tk) -> bool {
        if self.check(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &Tk) -> bool {
        if self.check(kind) {
            self.bump();
            true
        } else {
            self.err_expected(kind.description());
            false
        }
    }

    fn at_keyword(&self, keyword: Atom) -> bool {
        matches!(self.cur().kind, Tk::Ident(a) if a == keyword)
    }

    fn eat_keyword(&mut self, keyword: Atom) -> bool {
        if self.at_keyword(keyword) {
            self.bump();
            true
        } else {
            false
        }
    }

    // ---- diagnostics -----------------------------------------------------------------

    fn err_expected(&mut self, what: &str) {
        let span = self.cur().span;
        let found = self.cur().kind.description();
        self.sink.emit(
            Diagnostic::error(format!("expected {what}, found {found}"))
                .with_code(ErrorCode::UNEXPECTED_TOKEN)
                .with_primary(span, format!("expected {what}")),
        );
    }

    // ---- public entry points ---------------------------------------------------------

    /// Parses a whole source file into a [`Crate`].
    pub fn parse_crate(&mut self) -> Crate {
        let lo = self.lo();
        let attrs = self.parse_inner_attrs();
        let mut items = Vec::new();
        while !self.at_eof() {
            let before = self.pos;
            items.push(self.parse_item());
            if self.pos == before {
                // The item parser made no progress; skip a token to avoid looping.
                self.bump();
            }
        }
        Crate { span: self.span_from(lo), attrs, items }
    }

    /// Parses a single expression, then expects end of input.
    pub fn parse_expr_entry(&mut self) -> Expr {
        let expr = self.parse_expr();
        self.expect_eof();
        expr
    }

    /// Parses a single item, then expects end of input.
    pub fn parse_item_entry(&mut self) -> Item {
        let item = self.parse_item();
        self.expect_eof();
        item
    }

    /// Parses a single type, then expects end of input.
    pub fn parse_type_entry(&mut self) -> Type {
        let ty = self.parse_type();
        self.expect_eof();
        ty
    }

    /// Parses a single pattern, then expects end of input.
    pub fn parse_pat_entry(&mut self) -> Pat {
        let pat = self.parse_pat();
        self.expect_eof();
        pat
    }

    /// Parses a single statement, then expects end of input.
    pub fn parse_stmt_entry(&mut self) -> Stmt {
        let stmt = self.parse_stmt();
        self.expect_eof();
        stmt
    }

    /// Parses a single brace-delimited block, then expects end of input.
    pub fn parse_block_entry(&mut self) -> Block {
        let block = self.parse_block();
        self.expect_eof();
        block
    }

    fn expect_eof(&mut self) {
        if !self.at_eof() {
            self.err_expected("end of input");
        }
    }

    // ---- items -----------------------------------------------------------------------

    fn parse_item(&mut self) -> Item {
        let lo = self.lo();
        let attrs = self.parse_outer_attrs();
        let vis = self.parse_visibility();
        // Optional `const` / `async` / `unsafe` qualifiers precede `fn`/`impl`/`trait`.
        let mut n = 0;
        let (mut is_const, mut is_async, mut is_unsafe) = (false, false, false);
        loop {
            match self.peek_kind(n) {
                Tk::Ident(a) if a == *kw::CONST => is_const = true,
                Tk::Ident(a) if a == *kw::ASYNC => is_async = true,
                Tk::Ident(a) if a == *kw::UNSAFE => is_unsafe = true,
                _ => break,
            }
            n += 1;
        }
        let following = self.peek_kind(n);

        let kind = if matches!(following, Tk::Ident(a) if a == *kw::FN) {
            for _ in 0..n {
                self.bump();
            }
            ItemKind::Fn(Box::new(self.parse_fn(is_const, is_async, is_unsafe)))
        } else if matches!(following, Tk::Ident(a) if a == *kw::EXTERN) {
            for _ in 0..n {
                self.bump();
            }
            self.parse_extern_item(is_const, is_async, is_unsafe)
        } else if is_unsafe && matches!(following, Tk::Ident(a) if a == *kw::TRAIT) {
            self.bump(); // `unsafe`
            ItemKind::Trait(Box::new(self.parse_trait(true)))
        } else if is_unsafe && matches!(following, Tk::Ident(a) if a == *kw::IMPL) {
            self.bump(); // `unsafe`
            ItemKind::Impl(Box::new(self.parse_impl(true)))
        } else if self.at_keyword(*kw::FN) {
            ItemKind::Fn(Box::new(self.parse_fn(false, false, false)))
        } else if self.at_keyword(*kw::STRUCT) {
            ItemKind::Struct(Box::new(self.parse_struct()))
        } else if self.at_keyword(*kw::ENUM) {
            ItemKind::Enum(Box::new(self.parse_enum()))
        } else if self.at_keyword(*kw::TYPE) {
            ItemKind::TypeAlias(Box::new(self.parse_type_alias()))
        } else if self.at_keyword(*kw::CONST) {
            ItemKind::Const(Box::new(self.parse_const()))
        } else if self.at_keyword(*kw::STATIC) {
            ItemKind::Static(Box::new(self.parse_static()))
        } else if self.at_keyword(*kw::USE) {
            ItemKind::Use(Box::new(self.parse_use()))
        } else if self.at_keyword(*kw::MOD) {
            ItemKind::Mod(Box::new(self.parse_mod()))
        } else if self.at_keyword(*kw::IMPL) {
            ItemKind::Impl(Box::new(self.parse_impl(false)))
        } else if self.at_keyword(*kw::TRAIT) {
            ItemKind::Trait(Box::new(self.parse_trait(false)))
        } else if self.at_keyword(*kw::MACRO_RULES) && matches!(self.peek_kind(1), Tk::Not) {
            self.bump(); // `macro_rules`
            self.bump(); // `!`
            let ident = self.parse_ident();
            let (delim, tokens) = self.parse_mac_args();
            if !matches!(delim, MacDelim::Brace) {
                self.eat(&Tk::Semi);
            }
            ItemKind::MacroDef(Box::new(MacroDef { ident, delim, tokens }))
        } else if matches!(self.cur().kind, Tk::Ident(_) | Tk::RawIdent(_)) {
            // An item-position macro invocation: `path! { .. }` / `path!(..);`.
            let path = self.parse_path(PathStyle::Expr);
            if self.check(&Tk::Not) {
                self.bump();
                let (delim, tokens) = self.parse_mac_args();
                if !matches!(delim, MacDelim::Brace) {
                    self.eat(&Tk::Semi);
                }
                ItemKind::MacCall(Box::new(MacCall { path, delim, tokens }))
            } else {
                self.err_expected("an item");
                self.recover_to_item();
                ItemKind::Err
            }
        } else {
            self.err_expected("an item");
            self.recover_to_item();
            ItemKind::Err
        };
        Item { span: self.span_from(lo), attrs, vis, kind }
    }

    /// Parses an `extern` item once the qualifiers are consumed and `extern` is current:
    /// `extern crate ..`, an `extern "abi"? { .. }` foreign block, or an `extern "abi"? fn`.
    fn parse_extern_item(&mut self, is_const: bool, is_async: bool, is_unsafe: bool) -> ItemKind {
        self.eat_keyword(*kw::EXTERN);
        if self.at_keyword(*kw::CRATE) {
            return ItemKind::ExternCrate(Box::new(self.parse_extern_crate()));
        }
        // An optional ABI string literal: `extern "C"`.
        let abi = if let Tk::Literal(lit) = self.cur().kind.clone() {
            if matches!(lit.kind, LexLitKind::Str) {
                self.bump();
                Some(lit.symbol)
            } else {
                None
            }
        } else {
            None
        };
        if self.at_keyword(*kw::FN) {
            // `extern "C" fn` / bare `extern fn` (implicit ABI, recorded as the empty atom).
            let mut f = self.parse_fn(is_const, is_async, is_unsafe);
            f.abi = Some(abi.unwrap_or(*kw::EMPTY));
            ItemKind::Fn(Box::new(f))
        } else {
            ItemKind::ForeignMod(Box::new(self.parse_foreign_mod(abi)))
        }
    }

    fn parse_extern_crate(&mut self) -> ExternCrate {
        self.eat_keyword(*kw::CRATE);
        let ident = self.parse_ident();
        let rename = if self.eat_keyword(*kw::AS) { Some(self.parse_ident()) } else { None };
        self.eat(&Tk::Semi);
        ExternCrate { ident, rename }
    }

    fn parse_foreign_mod(&mut self, abi: Option<Atom>) -> ForeignMod {
        self.expect(&Tk::OpenBrace);
        let mut items = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            items.push(self.parse_item());
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&Tk::CloseBrace);
        ForeignMod { abi, items }
    }

    // ---- generics --------------------------------------------------------------------

    fn parse_generics(&mut self) -> Generics {
        if !self.check(&Tk::Lt) {
            return Generics::default();
        }
        self.bump(); // `<`
        let mut params = Vec::new();
        while !self.at_gt() && !self.at_eof() {
            let before = self.pos;
            params.push(self.parse_generic_param());
            if self.pos == before && self.pending.is_none() {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect_gt();
        Generics { params, where_clause: None }
    }

    fn parse_generic_param(&mut self) -> GenericParam {
        let lo = self.lo();
        if let Tk::Lifetime(name) = self.cur().kind {
            self.bump();
            let span = self.span_from(lo);
            let lifetime = Lifetime { span, ident: Ident { name, span, is_raw: false } };
            let bounds = if self.eat(&Tk::Colon) { self.parse_bounds() } else { Vec::new() };
            return GenericParam { span: self.span_from(lo), kind: GenericParamKind::Lifetime(lifetime), bounds };
        }
        if self.at_keyword(*kw::CONST) {
            self.bump();
            let ident = self.parse_ident();
            self.expect(&Tk::Colon);
            let ty = self.parse_type();
            return GenericParam {
                span: self.span_from(lo),
                kind: GenericParamKind::Const(ident, ty),
                bounds: Vec::new(),
            };
        }
        let ident = self.parse_ident();
        let bounds = if self.eat(&Tk::Colon) { self.parse_bounds() } else { Vec::new() };
        GenericParam { span: self.span_from(lo), kind: GenericParamKind::Type(ident), bounds }
    }

    fn parse_bounds(&mut self) -> Vec<GenericBound> {
        let mut bounds = Vec::new();
        while let Some(bound) = self.parse_opt_bound() {
            bounds.push(bound);
            if !self.eat(&Tk::Plus) {
                break;
            }
        }
        bounds
    }

    fn parse_opt_bound(&mut self) -> Option<GenericBound> {
        if let Tk::Lifetime(name) = self.cur().kind {
            let lo = self.lo();
            self.bump();
            let span = self.span_from(lo);
            return Some(GenericBound::Outlives(Lifetime { span, ident: Ident { name, span, is_raw: false } }));
        }
        // An optional higher-ranked binder `for<'a>` precedes the trait path.
        let binder = self.parse_opt_for_binder();
        // A relaxed bound `?Trait` (e.g. `?Sized`).
        let maybe = self.eat(&Tk::Question);
        if matches!(self.cur().kind, Tk::Ident(_) | Tk::RawIdent(_)) {
            return Some(GenericBound::Trait(maybe, binder, self.parse_path(PathStyle::Type)));
        }
        None
    }

    /// Parses an optional higher-ranked binder `for<'a, 'b>`, returning the bound lifetime
    /// parameters (empty when no `for` is present).
    fn parse_opt_for_binder(&mut self) -> Vec<GenericParam> {
        if !(self.at_keyword(*kw::FOR) && matches!(self.peek_kind(1), Tk::Lt)) {
            return Vec::new();
        }
        self.bump(); // `for`
        self.bump(); // `<`
        let mut params = Vec::new();
        while !self.at_gt() && !self.at_eof() {
            let before = self.pos;
            params.push(self.parse_generic_param());
            if self.pos == before && self.pending.is_none() {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect_gt();
        params
    }

    fn parse_opt_where(&mut self) -> Option<WhereClause> {
        if !self.at_keyword(*kw::WHERE) {
            return None;
        }
        let lo = self.lo();
        self.bump(); // `where`
        let mut predicates = Vec::new();
        while !self.check(&Tk::OpenBrace) && !self.check(&Tk::Semi) && !self.check(&Tk::Eq) && !self.at_eof() {
            let before = self.pos;
            predicates.push(self.parse_where_predicate());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        Some(WhereClause { span: self.span_from(lo), predicates })
    }

    fn parse_where_predicate(&mut self) -> WherePredicate {
        let lo = self.lo();
        let bounded = if let Tk::Lifetime(name) = self.cur().kind {
            self.bump();
            let span = self.span_from(lo);
            WhereBounded::Lifetime(Lifetime { span, ident: Ident { name, span, is_raw: false } })
        } else {
            WhereBounded::Type(self.parse_type())
        };
        self.expect(&Tk::Colon);
        let bounds = self.parse_bounds();
        WherePredicate { span: self.span_from(lo), bounded, bounds }
    }

    fn at_item_start(&self) -> bool {
        [
            *kw::FN, *kw::STRUCT, *kw::ENUM, *kw::TYPE, *kw::CONST, *kw::STATIC, *kw::USE, *kw::MOD,
            *kw::IMPL, *kw::TRAIT, *kw::PUB, *kw::ASYNC, *kw::UNSAFE, *kw::EXTERN,
        ]
        .iter()
        .any(|&k| self.at_keyword(k))
    }

    fn parse_impl(&mut self, is_unsafe: bool) -> ImplItem {
        self.eat_keyword(*kw::IMPL);
        let mut generics = self.parse_generics();
        let first_ty = self.parse_type();
        let (trait_, self_ty) = if self.eat_keyword(*kw::FOR) {
            // `impl Trait for Type` — the first type was the trait reference.
            (Some(first_ty), self.parse_type())
        } else {
            (None, first_ty)
        };
        generics.where_clause = self.parse_opt_where();
        let items = self.parse_braced_items();
        ImplItem { is_unsafe, generics, trait_, self_ty, items }
    }

    fn parse_trait(&mut self, is_unsafe: bool) -> TraitItem {
        self.eat_keyword(*kw::TRAIT);
        let ident = self.parse_ident();
        let mut generics = self.parse_generics();
        let bounds = if self.eat(&Tk::Colon) { self.parse_bounds() } else { Vec::new() };
        generics.where_clause = self.parse_opt_where();
        let items = self.parse_braced_items();
        TraitItem { is_unsafe, ident, generics, bounds, items }
    }

    fn parse_braced_items(&mut self) -> Vec<Item> {
        self.expect(&Tk::OpenBrace);
        let mut items = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            items.push(self.parse_item());
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&Tk::CloseBrace);
        items
    }

    /// Parses an optional method `self` receiver at the start of a parameter list.
    fn parse_opt_receiver(&mut self) -> Option<SelfParam> {
        let lo = self.lo();
        if self.at_keyword(*kw::SELF_VALUE) {
            self.bump();
            return Some(SelfParam { span: self.span_from(lo), reference: None, is_mut: false });
        }
        if self.at_keyword(*kw::MUT) && matches!(self.peek_kind(1), Tk::Ident(a) if a == *kw::SELF_VALUE) {
            self.bump(); // mut
            self.bump(); // self
            return Some(SelfParam { span: self.span_from(lo), reference: None, is_mut: true });
        }
        if self.check(&Tk::And) {
            // `&self`, `&mut self`, `&'a self`, `&'a mut self`: look past the lifetime/mut.
            let mut n = 1;
            if matches!(self.peek_kind(n), Tk::Lifetime(_)) {
                n += 1;
            }
            if matches!(self.peek_kind(n), Tk::Ident(a) if a == *kw::MUT) {
                n += 1;
            }
            if matches!(self.peek_kind(n), Tk::Ident(a) if a == *kw::SELF_VALUE) {
                self.bump(); // &
                let lifetime = self.parse_opt_lifetime();
                let is_mut = self.eat_keyword(*kw::MUT);
                self.eat_keyword(*kw::SELF_VALUE);
                return Some(SelfParam { span: self.span_from(lo), reference: Some(lifetime), is_mut });
            }
        }
        None
    }

    fn parse_struct(&mut self) -> StructDef {
        self.eat_keyword(*kw::STRUCT);
        let ident = self.parse_ident();
        let mut generics = self.parse_generics();
        let body = if self.check(&Tk::OpenParen) {
            // Tuple struct: the where-clause follows the fields.
            let fields = self.parse_tuple_fields();
            generics.where_clause = self.parse_opt_where();
            self.expect(&Tk::Semi);
            VariantData::Tuple(fields)
        } else {
            // Named or unit struct: the where-clause precedes the body.
            generics.where_clause = self.parse_opt_where();
            if self.check(&Tk::OpenBrace) {
                self.parse_named_fields()
            } else {
                self.expect(&Tk::Semi);
                VariantData::Unit
            }
        };
        StructDef { ident, generics, body }
    }

    fn parse_named_fields(&mut self) -> VariantData {
        self.expect(&Tk::OpenBrace);
        let mut fields = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            let field_lo = self.lo();
            let attrs = self.parse_outer_attrs();
            let vis = self.parse_visibility();
            let ident = self.parse_ident();
            self.expect(&Tk::Colon);
            let ty = self.parse_type();
            fields.push(FieldDef { span: self.span_from(field_lo), attrs, vis, ident: Some(ident), ty });
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseBrace);
        VariantData::Named(fields)
    }

    fn parse_tuple_fields(&mut self) -> Vec<FieldDef> {
        self.expect(&Tk::OpenParen);
        let mut fields = Vec::new();
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            let field_lo = self.lo();
            let attrs = self.parse_outer_attrs();
            let vis = self.parse_visibility();
            let ty = self.parse_type();
            fields.push(FieldDef { span: self.span_from(field_lo), attrs, vis, ident: None, ty });
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        fields
    }

    fn parse_enum(&mut self) -> EnumDef {
        self.eat_keyword(*kw::ENUM);
        let ident = self.parse_ident();
        let mut generics = self.parse_generics();
        generics.where_clause = self.parse_opt_where();
        self.expect(&Tk::OpenBrace);
        let mut variants = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            variants.push(self.parse_variant());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseBrace);
        EnumDef { ident, generics, variants }
    }

    fn parse_variant(&mut self) -> Variant {
        let lo = self.lo();
        let attrs = self.parse_outer_attrs();
        let ident = self.parse_ident();
        let body = if self.check(&Tk::OpenBrace) {
            self.parse_named_fields()
        } else if self.check(&Tk::OpenParen) {
            VariantData::Tuple(self.parse_tuple_fields())
        } else {
            VariantData::Unit
        };
        let disc = if self.eat(&Tk::Eq) { Some(Box::new(self.parse_expr())) } else { None };
        Variant { span: self.span_from(lo), attrs, ident, body, disc }
    }

    fn parse_type_alias(&mut self) -> TypeAlias {
        self.eat_keyword(*kw::TYPE);
        let ident = self.parse_ident();
        let mut generics = self.parse_generics();
        generics.where_clause = self.parse_opt_where();
        let ty = if self.eat(&Tk::Eq) { Some(self.parse_type()) } else { None };
        self.expect(&Tk::Semi);
        TypeAlias { ident, generics, ty }
    }

    fn parse_const(&mut self) -> ConstItem {
        self.eat_keyword(*kw::CONST);
        let ident = self.parse_ident();
        self.expect(&Tk::Colon);
        let ty = self.parse_type();
        let expr = if self.eat(&Tk::Eq) { Some(Box::new(self.parse_expr())) } else { None };
        self.expect(&Tk::Semi);
        ConstItem { ident, ty, expr }
    }

    fn parse_static(&mut self) -> StaticItem {
        self.eat_keyword(*kw::STATIC);
        let is_mut = self.eat_keyword(*kw::MUT);
        let ident = self.parse_ident();
        self.expect(&Tk::Colon);
        let ty = self.parse_type();
        let expr = if self.eat(&Tk::Eq) { Some(Box::new(self.parse_expr())) } else { None };
        self.expect(&Tk::Semi);
        StaticItem { ident, is_mut, ty, expr }
    }

    fn parse_mod(&mut self) -> ModItem {
        self.eat_keyword(*kw::MOD);
        let ident = self.parse_ident();
        if self.eat(&Tk::Semi) {
            return ModItem { ident, items: None };
        }
        self.expect(&Tk::OpenBrace);
        let mut items = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            items.push(self.parse_item());
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&Tk::CloseBrace);
        ModItem { ident, items: Some(items) }
    }

    fn parse_use(&mut self) -> UseTree {
        self.eat_keyword(*kw::USE);
        let tree = self.parse_use_tree();
        self.expect(&Tk::Semi);
        tree
    }

    fn parse_use_tree(&mut self) -> UseTree {
        let lo = self.lo();
        let mut segments = Vec::new();
        loop {
            if self.check(&Tk::Star) {
                self.bump();
                let prefix = Path { span: self.span_from(lo), segments, qself: None };
                return UseTree { span: self.span_from(lo), prefix, kind: UseTreeKind::Glob };
            }
            if self.check(&Tk::OpenBrace) {
                let nested = self.parse_use_group();
                let prefix = Path { span: self.span_from(lo), segments, qself: None };
                return UseTree { span: self.span_from(lo), prefix, kind: UseTreeKind::Nested(nested) };
            }
            if matches!(self.cur().kind, Tk::Ident(_) | Tk::RawIdent(_)) {
                let seg_lo = self.lo();
                let ident = self.parse_ident();
                segments.push(PathSegment { span: self.span_from(seg_lo), ident, args: None });
                if self.check(&Tk::PathSep) {
                    self.bump();
                    continue;
                }
            }
            break;
        }
        let alias = if self.eat_keyword(*kw::AS) { Some(self.parse_ident()) } else { None };
        let prefix = Path { span: self.span_from(lo), segments, qself: None };
        UseTree { span: self.span_from(lo), prefix, kind: UseTreeKind::Simple(alias) }
    }

    fn parse_use_group(&mut self) -> Vec<UseTree> {
        self.expect(&Tk::OpenBrace);
        let mut trees = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            trees.push(self.parse_use_tree());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseBrace);
        trees
    }

    fn parse_fn(&mut self, is_const: bool, is_async: bool, is_unsafe: bool) -> Fn {
        self.eat_keyword(*kw::FN);
        let ident = self.parse_ident();
        let mut generics = self.parse_generics();
        self.expect(&Tk::OpenParen);
        let receiver = self.parse_opt_receiver();
        if receiver.is_some() {
            self.eat(&Tk::Comma);
        }
        let mut inputs = SmallVec::new();
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            inputs.push(self.parse_param());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        let output = if self.eat(&Tk::RArrow) { Some(self.parse_type()) } else { None };
        generics.where_clause = self.parse_opt_where();
        let body = if self.check(&Tk::OpenBrace) {
            Some(self.parse_block())
        } else {
            self.eat(&Tk::Semi);
            None
        };
        Fn { is_const, is_async, is_unsafe, abi: None, ident, generics, receiver, inputs, output, body }
    }

    fn parse_param(&mut self) -> Param {
        let lo = self.lo();
        let pat = self.parse_pat();
        self.expect(&Tk::Colon);
        let ty = self.parse_type();
        Param { span: self.span_from(lo), pat, ty }
    }

    fn parse_visibility(&mut self) -> Visibility {
        let lo = self.lo();
        if self.eat_keyword(*kw::PUB) {
            // `pub(crate)` / `pub(in path)` restrictions are skipped for this slice.
            if self.check(&Tk::OpenParen) {
                self.skip_balanced(&Tk::OpenParen, &Tk::CloseParen);
            }
            Visibility { span: self.span_from(lo), kind: VisibilityKind::Public }
        } else {
            Visibility { span: Span::new(lo, lo), kind: VisibilityKind::Inherited }
        }
    }

    fn parse_outer_attrs(&mut self) -> Vec<Attribute> {
        let mut attrs = Vec::new();
        while self.check(&Tk::Pound) && !matches!(self.peek_kind(1), Tk::Not) {
            if let Some(attr) = self.parse_attr() {
                attrs.push(attr);
            } else {
                break;
            }
        }
        attrs
    }

    fn parse_inner_attrs(&mut self) -> Vec<Attribute> {
        let mut attrs = Vec::new();
        while self.check(&Tk::Pound) && matches!(self.peek_kind(1), Tk::Not) {
            if let Some(attr) = self.parse_attr() {
                attrs.push(attr);
            } else {
                break;
            }
        }
        attrs
    }

    fn parse_attr(&mut self) -> Option<Attribute> {
        let lo = self.lo();
        self.bump(); // `#`
        let style = if self.eat(&Tk::Not) { AttrStyle::Inner } else { AttrStyle::Outer };
        if !self.expect(&Tk::OpenBracket) {
            return None;
        }
        let path = self.parse_simple_path();
        // Capture the raw argument text after the path (e.g. `(Clone)`, ` = "doc"`).
        let args_start = self.prev_hi;
        let args_end = self.skip_to_close_bracket();
        let raw = self.text_between(args_start, args_end);
        let args = if raw.trim().is_empty() { None } else { Some(Atom::new(raw)) };
        Some(Attribute { span: self.span_from(lo), style, path, args })
    }

    // ---- statements and blocks -------------------------------------------------------

    fn parse_block(&mut self) -> Block {
        let lo = self.lo();
        self.expect(&Tk::OpenBrace);
        let mut stmts = SmallVec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            stmts.push(self.parse_stmt());
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&Tk::CloseBrace);
        Block { span: self.span_from(lo), stmts }
    }

    fn parse_stmt(&mut self) -> Stmt {
        let lo = self.lo();
        // Outer attributes lead the statement (`#[cfg(..)] let x = ..;`). For an item-in-block
        // they bind to the statement, which round-trips identically.
        let attrs = self.parse_outer_attrs();
        let kind = if self.check(&Tk::Semi) {
            self.bump();
            StmtKind::Empty
        } else if self.at_keyword(*kw::LET) {
            StmtKind::Local(Box::new(self.parse_local()))
        } else if self.at_item_in_block() {
            StmtKind::Item(Box::new(self.parse_item()))
        } else if self.at_block_like_expr() {
            // A statement beginning with a block-like expression (`if`, `{`, `loop`, `while`,
            // ...) is just that expression: a following binary operator OR a `(`/`[` starts a
            // NEW statement, so we parse the primary directly (no Pratt, no postfix).
            let expr = self.parse_primary();
            if self.eat(&Tk::Semi) { StmtKind::Semi(Box::new(expr)) } else { StmtKind::Expr(Box::new(expr)) }
        } else {
            let expr = self.parse_expr();
            if self.eat(&Tk::Semi) {
                StmtKind::Semi(Box::new(expr))
            } else if self.check(&Tk::CloseBrace) {
                // Trailing expression: the block's value.
                StmtKind::Expr(Box::new(expr))
            } else {
                self.err_expected("`;`");
                StmtKind::Semi(Box::new(expr))
            }
        };
        Stmt { span: self.span_from(lo), attrs, kind }
    }

    fn parse_local(&mut self) -> Local {
        let lo = self.lo();
        self.eat_keyword(*kw::LET);
        let pat = self.parse_pat();
        let ty = if self.eat(&Tk::Colon) { Some(self.parse_type()) } else { None };
        let init = if self.eat(&Tk::Eq) { Some(Box::new(self.parse_expr())) } else { None };
        // `let pat = expr else { .. };`
        let else_block =
            if init.is_some() && self.eat_keyword(*kw::ELSE) { Some(Box::new(self.parse_block())) } else { None };
        self.expect(&Tk::Semi);
        Local { span: self.span_from(lo), pat, ty, init, else_block }
    }

    // ---- patterns --------------------------------------------------------------------

    fn parse_pat(&mut self) -> Pat {
        let lo = self.lo();
        self.eat(&Tk::Or); // optional leading `|`
        let first = self.parse_pat_no_or();
        if !self.check(&Tk::Or) {
            return first;
        }
        let mut pats = vec![first];
        while self.eat(&Tk::Or) {
            pats.push(self.parse_pat_no_or());
        }
        Pat { span: self.span_from(lo), kind: PatKind::Or(pats) }
    }

    fn parse_pat_no_or(&mut self) -> Pat {
        let lo = self.lo();
        // `ref` / `mut` / `ref mut` binding modes precede an identifier binding.
        if self.at_keyword(*kw::REF) || self.at_keyword(*kw::MUT) {
            let by_ref = self.eat_keyword(*kw::REF);
            let mutable = self.eat_keyword(*kw::MUT);
            let ident = self.parse_ident();
            let sub = self.parse_opt_pat_sub();
            return Pat {
                span: self.span_from(lo),
                kind: PatKind::Ident(BindingMode { by_ref, mutable }, ident, sub),
            };
        }
        let kind = match self.cur().kind.clone() {
            Tk::Ident(a) if a == *kw::UNDERSCORE => {
                self.bump();
                PatKind::Wild
            }
            Tk::DotDot => {
                self.bump();
                PatKind::Rest
            }
            Tk::And | Tk::AndAnd => self.parse_ref_pat(),
            Tk::OpenParen => self.parse_tuple_pat(),
            Tk::OpenBracket => self.parse_slice_pat(),
            Tk::DotDotEq => {
                self.bump();
                PatKind::Range(None, Some(self.parse_range_pat_bound()), RangeLimits::Closed)
            }
            Tk::Literal(_) | Tk::Minus => {
                let lo_expr = Box::new(self.parse_pat_lit());
                if self.eat(&Tk::DotDotEq) {
                    PatKind::Range(Some(lo_expr), Some(self.parse_range_pat_bound()), RangeLimits::Closed)
                } else if self.eat(&Tk::DotDot) {
                    let hi = if self.at_range_pat_bound() { Some(self.parse_range_pat_bound()) } else { None };
                    PatKind::Range(Some(lo_expr), hi, RangeLimits::HalfOpen)
                } else {
                    PatKind::Lit(lo_expr)
                }
            }
            Tk::Ident(a) if a == *kw::TRUE || a == *kw::FALSE => {
                self.bump();
                let span = self.span_from(lo);
                PatKind::Lit(Box::new(Expr::new(
                    ExprKind::Lit(Lit { span, kind: LitKind::Bool, symbol: a, suffix: None }),
                    span,
                )))
            }
            Tk::Ident(_) | Tk::RawIdent(_) => self.parse_path_pat(),
            _ => {
                self.err_expected("a pattern");
                PatKind::Err
            }
        };
        Pat { span: self.span_from(lo), kind }
    }

    /// Parses an optional `@ subpattern` following an identifier binding (`x @ Some(y)`).
    /// Uses [`parse_pat_no_or`](Self::parse_pat_no_or) so `a @ b | c` groups as `(a @ b) | c`.
    fn parse_opt_pat_sub(&mut self) -> Option<Box<Pat>> {
        if self.eat(&Tk::At) { Some(Box::new(self.parse_pat_no_or())) } else { None }
    }

    fn parse_pat_lit(&mut self) -> Expr {
        let lo = self.lo();
        let neg = self.eat(&Tk::Minus);
        if let Tk::Literal(lit) = self.cur().kind.clone() {
            self.bump();
            let span = self.span_from(lo);
            let expr = Expr::new(ExprKind::Lit(map_lit(&lit, span)), span);
            if neg {
                Expr::new(ExprKind::Unary(UnOp { node: UnOpKind::Neg, span }, Box::new(expr)), span)
            } else {
                expr
            }
        } else {
            self.err_expected("a literal");
            Expr::new(ExprKind::Err, self.span_from(lo))
        }
    }

    /// Whether the cursor begins a range-pattern endpoint (a literal or a path).
    fn at_range_pat_bound(&self) -> bool {
        matches!(self.cur().kind, Tk::Literal(_) | Tk::Minus | Tk::Ident(_) | Tk::RawIdent(_))
    }

    /// Parses a range-pattern endpoint: a (possibly negative) literal, or a path constant.
    fn parse_range_pat_bound(&mut self) -> Box<Expr> {
        if matches!(self.cur().kind, Tk::Literal(_) | Tk::Minus) {
            Box::new(self.parse_pat_lit())
        } else {
            let lo = self.lo();
            let path = self.parse_path(PathStyle::Expr);
            Box::new(Expr::new(ExprKind::Path(path), self.span_from(lo)))
        }
    }

    fn parse_ref_pat(&mut self) -> PatKind {
        let doubled = self.check(&Tk::AndAnd);
        self.bump();
        let is_mut = self.eat_keyword(*kw::MUT);
        let inner = self.parse_pat_no_or();
        if doubled {
            let inner_ref = Pat { span: inner.span, kind: PatKind::Ref(is_mut, Box::new(inner)) };
            PatKind::Ref(false, Box::new(inner_ref))
        } else {
            PatKind::Ref(is_mut, Box::new(inner))
        }
    }

    fn parse_tuple_pat(&mut self) -> PatKind {
        self.bump(); // `(`
        let mut elems = Vec::new();
        let mut trailing = false;
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            elems.push(self.parse_pat());
            if self.pos == before {
                self.bump();
            }
            if self.eat(&Tk::Comma) {
                trailing = true;
            } else {
                trailing = false;
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        if elems.len() == 1 && !trailing {
            elems.pop().map_or(PatKind::Err, |p| p.kind)
        } else {
            PatKind::Tuple(elems)
        }
    }

    fn parse_slice_pat(&mut self) -> PatKind {
        self.bump(); // `[`
        let mut elems = Vec::new();
        while !self.check(&Tk::CloseBracket) && !self.at_eof() {
            let before = self.pos;
            elems.push(self.parse_pat());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseBracket);
        PatKind::Slice(elems)
    }

    fn parse_path_pat(&mut self) -> PatKind {
        let path = self.parse_path(PathStyle::Expr);
        if self.check(&Tk::OpenParen) {
            PatKind::TupleStruct(path, self.parse_pat_paren_seq())
        } else if self.check(&Tk::OpenBrace) {
            let (fields, rest) = self.parse_pat_struct_fields();
            PatKind::Struct(path, fields, rest)
        } else if self.check(&Tk::DotDotEq) || self.check(&Tk::DotDot) {
            // A path-start range pattern, e.g. `MIN..=MAX`.
            let span = path.span;
            let lo_expr = Box::new(Expr::new(ExprKind::Path(path), span));
            let limits = if self.eat(&Tk::DotDotEq) {
                RangeLimits::Closed
            } else {
                self.bump();
                RangeLimits::HalfOpen
            };
            let hi = if self.at_range_pat_bound() { Some(self.parse_range_pat_bound()) } else { None };
            PatKind::Range(Some(lo_expr), hi, limits)
        } else if path.segments.len() == 1 && path.segments.first().is_some_and(|s| s.args.is_none()) {
            // A bare single-segment path is a binding (resolution decides later), possibly
            // with an `@`-subpattern as in `x @ Some(y)`.
            match path.segments.into_iter().next() {
                Some(seg) => {
                    let sub = self.parse_opt_pat_sub();
                    PatKind::Ident(BindingMode::default(), seg.ident, sub)
                }
                None => PatKind::Err,
            }
        } else {
            PatKind::Path(path)
        }
    }

    fn parse_pat_paren_seq(&mut self) -> Vec<Pat> {
        self.expect(&Tk::OpenParen);
        let mut pats = Vec::new();
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            pats.push(self.parse_pat());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        pats
    }

    fn parse_pat_struct_fields(&mut self) -> (Vec<FieldPat>, bool) {
        self.expect(&Tk::OpenBrace);
        let mut fields = Vec::new();
        let mut rest = false;
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            if self.check(&Tk::DotDot) {
                self.bump();
                rest = true;
                break;
            }
            let before = self.pos;
            let field_lo = self.lo();
            let ident = self.parse_ident();
            let (pat, shorthand) = if self.eat(&Tk::Colon) {
                (Box::new(self.parse_pat()), false)
            } else {
                // Struct-field shorthand `Point { x, y }` never takes an `@`-subpattern.
                let kind = PatKind::Ident(BindingMode::default(), ident.clone(), None);
                (Box::new(Pat { span: ident.span, kind }), true)
            };
            fields.push(FieldPat { span: self.span_from(field_lo), ident, pat, shorthand });
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseBrace);
        (fields, rest)
    }

    // ---- types -----------------------------------------------------------------------

    fn parse_type(&mut self) -> Type {
        let lo = self.lo();
        let kind = match self.cur().kind {
            Tk::Ident(a) if a == *kw::UNDERSCORE => {
                self.bump();
                TypeKind::Infer
            }
            Tk::Not => {
                self.bump();
                TypeKind::Never
            }
            Tk::Ident(a) if a == *kw::DYN => {
                self.bump();
                TypeKind::TraitObject(self.parse_bounds())
            }
            Tk::Ident(a) if a == *kw::IMPL => {
                self.bump();
                TypeKind::ImplTrait(self.parse_bounds())
            }
            Tk::Ident(a) if a == *kw::FN => self.parse_bare_fn_type(Vec::new()),
            Tk::Ident(a) if a == *kw::FOR && matches!(self.peek_kind(1), Tk::Lt) => {
                self.parse_for_prefixed_type()
            }
            Tk::Lt => TypeKind::Path(self.parse_qpath(PathStyle::Type)),
            Tk::Ident(_) | Tk::RawIdent(_) => TypeKind::Path(self.parse_path(PathStyle::Type)),
            Tk::OpenParen => self.parse_tuple_or_paren_type(),
            Tk::And | Tk::AndAnd => self.parse_ref_type(),
            Tk::Star => self.parse_ptr_type(),
            Tk::OpenBracket => self.parse_slice_or_array_type(),
            _ => {
                self.err_expected("a type");
                TypeKind::Err
            }
        };
        Type { span: self.span_from(lo), kind }
    }

    fn parse_ref_type(&mut self) -> TypeKind {
        let doubled = self.check(&Tk::AndAnd);
        self.bump(); // `&` or `&&`
        let lifetime = self.parse_opt_lifetime();
        let is_mut = self.eat_keyword(*kw::MUT);
        let inner = self.parse_type();
        if doubled {
            // `&&T` is `&(&T)`; the lifetime/mut bind to the inner reference.
            let inner_ref = Type { span: inner.span, kind: TypeKind::Ref(lifetime, is_mut, Box::new(inner)) };
            TypeKind::Ref(None, false, Box::new(inner_ref))
        } else {
            TypeKind::Ref(lifetime, is_mut, Box::new(inner))
        }
    }

    fn parse_ptr_type(&mut self) -> TypeKind {
        self.bump(); // `*`
        let is_mut = if self.eat_keyword(*kw::MUT) {
            true
        } else {
            self.eat_keyword(*kw::CONST);
            false
        };
        let inner = self.parse_type();
        TypeKind::Ptr(is_mut, Box::new(inner))
    }

    fn parse_slice_or_array_type(&mut self) -> TypeKind {
        self.bump(); // `[`
        let elem = self.parse_type();
        let kind = if self.eat(&Tk::Semi) {
            let len = self.parse_expr();
            TypeKind::Array(Box::new(elem), Box::new(len))
        } else {
            TypeKind::Slice(Box::new(elem))
        };
        self.expect(&Tk::CloseBracket);
        kind
    }

    fn parse_bare_fn_type(&mut self, binder: Vec<GenericParam>) -> TypeKind {
        self.eat_keyword(*kw::FN);
        self.expect(&Tk::OpenParen);
        let mut inputs = Vec::new();
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            inputs.push(self.parse_type());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        let output = if self.eat(&Tk::RArrow) { Some(Box::new(self.parse_type())) } else { None };
        TypeKind::BareFn(binder, inputs, output)
    }

    /// Parses a type that opens with a higher-ranked binder: `for<'a> fn(&'a u8)` (a bare
    /// function pointer) or `for<'a> Trait<&'a u8>` (a higher-ranked trait object).
    fn parse_for_prefixed_type(&mut self) -> TypeKind {
        let binder = self.parse_opt_for_binder();
        if self.at_keyword(*kw::FN) {
            return self.parse_bare_fn_type(binder);
        }
        // `for<'a> Trait + ..`: a (bare) trait object whose first bound carries the binder.
        let mut bounds = vec![GenericBound::Trait(false, binder, self.parse_path(PathStyle::Type))];
        while self.eat(&Tk::Plus) {
            match self.parse_opt_bound() {
                Some(bound) => bounds.push(bound),
                None => break,
            }
        }
        TypeKind::TraitObject(bounds)
    }

    /// Parses an optional loop label (`'name`, without a trailing `:`).
    fn parse_opt_label(&mut self) -> Option<Lifetime> {
        if matches!(self.cur().kind, Tk::Lifetime(_)) { self.parse_opt_lifetime() } else { None }
    }

    fn parse_opt_lifetime(&mut self) -> Option<Lifetime> {
        if let Tk::Lifetime(name) = self.cur().kind {
            let lo = self.lo();
            self.bump();
            let span = self.span_from(lo);
            Some(Lifetime { span, ident: Ident { name, span, is_raw: false } })
        } else {
            None
        }
    }

    fn parse_tuple_or_paren_type(&mut self) -> TypeKind {
        self.bump(); // `(`
        let mut elems = Vec::new();
        let mut trailing_comma = false;
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            elems.push(self.parse_type());
            if self.pos == before {
                self.bump();
            }
            if self.eat(&Tk::Comma) {
                trailing_comma = true;
            } else {
                trailing_comma = false;
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        if elems.len() == 1 && !trailing_comma {
            // `(T)` is just `T`.
            elems.pop().map_or(TypeKind::Err, |t| t.kind)
        } else {
            TypeKind::Tuple(elems)
        }
    }

    // ---- paths and identifiers -------------------------------------------------------

    fn parse_path(&mut self, style: PathStyle) -> Path {
        let lo = self.lo();
        let mut segments = Vec::new();
        loop {
            let seg_lo = self.lo();
            let ident = self.parse_ident();
            let args = self.parse_segment_args(style);
            segments.push(PathSegment { span: self.span_from(seg_lo), ident, args });
            if self.check(&Tk::PathSep) && matches!(self.peek_kind(1), Tk::Ident(_) | Tk::RawIdent(_)) {
                self.bump();
            } else {
                break;
            }
        }
        Path { span: self.span_from(lo), segments, qself: None }
    }

    /// Parses a qualified path `<Ty>::a` / `<Ty as Trait>::a::b`, with the cursor on the
    /// leading `<`. `style` governs how the trailing segments take generic arguments.
    fn parse_qpath(&mut self, style: PathStyle) -> Path {
        let lo = self.lo();
        self.bump(); // `<`
        let ty = self.parse_type();
        let mut segments = Vec::new();
        // `<Ty as Trait>` contributes the trait's segments; bare `<Ty>` contributes none.
        let position = if self.eat_keyword(*kw::AS) {
            let trait_path = self.parse_path(PathStyle::Type);
            let n = trait_path.segments.len();
            segments.extend(trait_path.segments);
            n
        } else {
            0
        };
        self.expect_gt(); // `>`
        // The associated-item tail: `::seg (:: seg)*`.
        self.expect(&Tk::PathSep);
        loop {
            let seg_lo = self.lo();
            let ident = self.parse_ident();
            let args = self.parse_segment_args(style);
            segments.push(PathSegment { span: self.span_from(seg_lo), ident, args });
            if self.check(&Tk::PathSep) && matches!(self.peek_kind(1), Tk::Ident(_) | Tk::RawIdent(_)) {
                self.bump();
            } else {
                break;
            }
        }
        let span = self.span_from(lo);
        let qself = Some(Box::new(QSelf { span, ty: Box::new(ty), position }));
        Path { span, segments, qself }
    }

    /// A path with no generic arguments, for attributes and `use` declarations.
    fn parse_simple_path(&mut self) -> Path {
        let lo = self.lo();
        let mut segments = Vec::new();
        loop {
            let seg_lo = self.lo();
            let ident = self.parse_ident();
            segments.push(PathSegment { span: self.span_from(seg_lo), ident, args: None });
            if self.check(&Tk::PathSep) && matches!(self.peek_kind(1), Tk::Ident(_) | Tk::RawIdent(_)) {
                self.bump();
            } else {
                break;
            }
        }
        Path { span: self.span_from(lo), segments, qself: None }
    }

    fn parse_segment_args(&mut self, style: PathStyle) -> Option<GenericArgs> {
        match style {
            // `Vec<T>` — angle brackets directly after the segment.
            PathStyle::Type if self.check(&Tk::Lt) => Some(self.parse_angle_args(false)),
            // `Fn(A) -> B` — the parenthesised trait sugar, in type position.
            PathStyle::Type if self.check(&Tk::OpenParen) => Some(self.parse_paren_args()),
            // `foo::<T>` — the turbofish form required in expression position.
            PathStyle::Expr if self.check(&Tk::PathSep) && matches!(self.peek_kind(1), Tk::Lt) => {
                self.bump(); // `::`
                Some(self.parse_angle_args(true))
            }
            _ => None,
        }
    }

    fn parse_paren_args(&mut self) -> GenericArgs {
        self.expect(&Tk::OpenParen);
        let mut inputs = Vec::new();
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            inputs.push(self.parse_type());
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        let output = if self.eat(&Tk::RArrow) { Some(Box::new(self.parse_type())) } else { None };
        GenericArgs::Parenthesized { inputs, output }
    }

    fn parse_angle_args(&mut self, turbofish: bool) -> GenericArgs {
        self.expect(&Tk::Lt);
        let mut args = Vec::new();
        while !self.at_gt() && !self.at_eof() {
            let before = self.pos;
            args.push(self.parse_generic_arg());
            if self.pos == before && self.pending.is_none() {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect_gt();
        GenericArgs::Angle { args, turbofish }
    }

    fn parse_generic_arg(&mut self) -> GenericArg {
        if matches!(self.cur().kind, Tk::Lifetime(_)) {
            if let Some(lifetime) = self.parse_opt_lifetime() {
                return GenericArg::Lifetime(lifetime);
            }
        }
        // An associated-type binding `Name = Type`.
        if matches!(self.cur().kind, Tk::Ident(_) | Tk::RawIdent(_)) && matches!(self.peek_kind(1), Tk::Eq) {
            let ident = self.parse_ident();
            self.expect(&Tk::Eq);
            return GenericArg::Binding(ident, self.parse_type());
        }
        if self.check(&Tk::OpenBrace) {
            self.bump();
            let expr = self.parse_expr();
            self.expect(&Tk::CloseBrace);
            return GenericArg::Const(Box::new(expr));
        }
        // A bare literal const argument (`Array<i32, 4>`): consume only the literal, so the
        // closing `>` is not mistaken for a greater-than operator.
        if let Tk::Literal(lit) = self.cur().kind.clone() {
            let lo = self.lo();
            self.bump();
            let span = self.span_from(lo);
            return GenericArg::Const(Box::new(Expr::new(ExprKind::Lit(map_lit(&lit, span)), span)));
        }
        GenericArg::Type(self.parse_type())
    }

    fn parse_ident(&mut self) -> Ident {
        let lo = self.lo();
        match self.cur().kind {
            Tk::Ident(name) => {
                self.bump();
                Ident { name, span: self.span_from(lo), is_raw: false }
            }
            Tk::RawIdent(name) => {
                self.bump();
                Ident { name, span: self.span_from(lo), is_raw: true }
            }
            _ => {
                self.err_expected("an identifier");
                Ident { name: Atom::new(""), span: Span::new(lo, lo), is_raw: false }
            }
        }
    }

    // ---- expressions (Pratt) ---------------------------------------------------------

    /// Parses an expression, lowest precedence first: assignment, then range, then the
    /// binary-operator Pratt ladder.
    pub fn parse_expr(&mut self) -> Expr {
        self.parse_assign()
    }

    /// Parses an expression in condition position (`if`/`while`/`match`/`for`), where a
    /// trailing `{` is the construct's block, not a struct literal.
    fn parse_cond_expr(&mut self) -> Expr {
        let saved = self.no_struct_literal;
        self.no_struct_literal = true;
        let expr = self.parse_expr();
        self.no_struct_literal = saved;
        expr
    }

    /// Runs `f` with the no-struct-literal restriction lifted — used inside any delimited
    /// sub-expression (parens, call arguments, indices, array/struct bodies), where struct
    /// literals are always allowed again.
    fn unrestricted<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = self.no_struct_literal;
        self.no_struct_literal = false;
        let result = f(self);
        self.no_struct_literal = saved;
        result
    }

    fn parse_struct_literal(&mut self, path: Path, lo: BytePos) -> Expr {
        self.bump(); // `{`
        let mut fields = Vec::new();
        let mut base = None;
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            if self.eat(&Tk::DotDot) {
                base = Some(Box::new(self.unrestricted(|p| p.parse_expr())));
                break;
            }
            let before = self.pos;
            let field_lo = self.lo();
            let attrs = self.parse_outer_attrs();
            let ident = self.parse_member();
            let (expr, shorthand) = if self.eat(&Tk::Colon) {
                (Box::new(self.unrestricted(|p| p.parse_expr())), false)
            } else {
                let path = Path::from_ident(ident.clone());
                (Box::new(Expr::new(ExprKind::Path(path), ident.span)), true)
            };
            fields.push(FieldExpr { span: self.span_from(field_lo), attrs, ident, expr, shorthand });
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseBrace);
        Expr::new(ExprKind::Struct(path, fields, base), self.span_from(lo))
    }

    /// Captures a macro's argument delimiter and the raw source text between the
    /// delimiters, skipping a balanced token tree.
    fn parse_mac_args(&mut self) -> (MacDelim, Atom) {
        let delim = match self.cur().kind {
            Tk::OpenParen => MacDelim::Paren,
            Tk::OpenBracket => MacDelim::Bracket,
            Tk::OpenBrace => MacDelim::Brace,
            _ => {
                self.err_expected("a macro delimiter `(`, `[`, or `{`");
                return (MacDelim::Paren, Atom::new(""));
            }
        };
        let open = self.bump_with();
        let inner_start = open.span.hi;
        let mut depth = 1u32;
        let mut inner_end = inner_start;
        while !self.at_eof() {
            match self.cur().kind {
                Tk::OpenParen | Tk::OpenBracket | Tk::OpenBrace => {
                    depth += 1;
                    self.bump();
                }
                Tk::CloseParen | Tk::CloseBracket | Tk::CloseBrace => {
                    depth -= 1;
                    if depth == 0 {
                        inner_end = self.cur().span.lo;
                        self.bump();
                        break;
                    }
                    self.bump();
                }
                _ => {
                    self.bump();
                }
            }
        }
        (delim, Atom::new(self.text_between(inner_start, inner_end)))
    }

    fn parse_assign(&mut self) -> Expr {
        let lhs = self.parse_range();
        if let Some(compound) = self.assign_op() {
            let op_lo = self.lo();
            self.bump();
            let op_span = self.span_from(op_lo);
            let rhs = self.parse_assign(); // assignment is right-associative
            let span = lhs.span.to(rhs.span);
            return match compound {
                None => Expr::new(ExprKind::Assign(Box::new(lhs), Box::new(rhs)), span),
                Some(node) => Expr::new(
                    ExprKind::AssignOp(BinOp { node, span: op_span }, Box::new(lhs), Box::new(rhs)),
                    span,
                ),
            };
        }
        lhs
    }

    /// Recognises an assignment operator at the cursor: `Some(None)` for plain `=`,
    /// `Some(Some(op))` for a compound `op=`, or `None` if there is no assignment.
    fn assign_op(&self) -> Option<Option<BinOpKind>> {
        Some(match self.cur().kind {
            Tk::Eq => None,
            Tk::PlusEq => Some(BinOpKind::Add),
            Tk::MinusEq => Some(BinOpKind::Sub),
            Tk::StarEq => Some(BinOpKind::Mul),
            Tk::SlashEq => Some(BinOpKind::Div),
            Tk::PercentEq => Some(BinOpKind::Rem),
            Tk::CaretEq => Some(BinOpKind::BitXor),
            Tk::AndEq => Some(BinOpKind::BitAnd),
            Tk::OrEq => Some(BinOpKind::BitOr),
            Tk::ShlEq => Some(BinOpKind::Shl),
            Tk::ShrEq => Some(BinOpKind::Shr),
            _ => return None,
        })
    }

    fn parse_range(&mut self) -> Expr {
        let lo = self.lo();
        // A range with no start: `..end` / `..=end` / `..`.
        if self.check(&Tk::DotDot) || self.check(&Tk::DotDotEq) {
            let limits = self.bump_range_limits();
            let end = self.parse_opt_range_end();
            return Expr::new(ExprKind::Range(None, end, limits), self.span_from(lo));
        }
        let start = self.parse_expr_bp(0);
        if self.check(&Tk::DotDot) || self.check(&Tk::DotDotEq) {
            let limits = self.bump_range_limits();
            let end = self.parse_opt_range_end();
            return Expr::new(ExprKind::Range(Some(Box::new(start)), end, limits), self.span_from(lo));
        }
        start
    }

    fn bump_range_limits(&mut self) -> RangeLimits {
        let closed = self.check(&Tk::DotDotEq);
        self.bump();
        if closed { RangeLimits::Closed } else { RangeLimits::HalfOpen }
    }

    fn parse_opt_range_end(&mut self) -> Option<Box<Expr>> {
        // A `{` after `..` is a block (e.g. a loop body), not the range's end.
        if self.starts_expr() && !self.check(&Tk::OpenBrace) {
            Some(Box::new(self.parse_expr_bp(0)))
        } else {
            None
        }
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Expr {
        let mut lhs = self.parse_cast();
        while let Some(op) = self.peek_binop() {
            let prec = op.precedence();
            if prec < min_bp {
                break;
            }
            let op_lo = self.lo();
            self.bump();
            let op_span = self.span_from(op_lo);
            // Left-associative: the right operand must bind more tightly.
            let rhs = self.parse_expr_bp(prec + 1);
            let span = lhs.span.to(rhs.span);
            lhs = Expr::new(
                ExprKind::Binary(BinOp { node: op, span: op_span }, Box::new(lhs), Box::new(rhs)),
                span,
            );
        }
        lhs
    }

    /// Parses a prefix expression followed by any `as Type` casts. Casts bind tighter than
    /// every binary operator but looser than the unary operators in `parse_prefix`.
    fn parse_cast(&mut self) -> Expr {
        let lo = self.lo();
        let mut expr = self.parse_prefix();
        while self.eat_keyword(*kw::AS) {
            let ty = self.parse_type();
            expr = Expr::new(ExprKind::Cast(Box::new(expr), Box::new(ty)), self.span_from(lo));
        }
        expr
    }

    fn parse_prefix(&mut self) -> Expr {
        let lo = self.lo();

        // Reference expressions: `&e`, `&mut e`, and `&&e` (a doubled reference).
        if self.check(&Tk::And) || self.check(&Tk::AndAnd) {
            let doubled = self.check(&Tk::AndAnd);
            self.bump();
            let is_mut = self.eat_keyword(*kw::MUT);
            let operand = self.parse_prefix();
            let inner = Expr::new(ExprKind::Ref(is_mut, Box::new(operand)), self.span_from(lo));
            return if doubled {
                Expr::new(ExprKind::Ref(false, Box::new(inner)), self.span_from(lo))
            } else {
                inner
            };
        }

        let unop = match self.cur().kind {
            Tk::Minus => Some(UnOpKind::Neg),
            Tk::Not => Some(UnOpKind::Not),
            Tk::Star => Some(UnOpKind::Deref),
            _ => None,
        };
        if let Some(node) = unop {
            let op_lo = self.lo();
            self.bump();
            let op_span = self.span_from(op_lo);
            let operand = self.parse_prefix();
            return Expr::new(
                ExprKind::Unary(UnOp { node, span: op_span }, Box::new(operand)),
                self.span_from(lo),
            );
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Expr {
        let lo = self.lo();
        let mut expr = self.parse_primary();
        loop {
            match self.cur().kind {
                Tk::OpenParen => {
                    let args = self.parse_call_args();
                    expr = Expr::new(ExprKind::Call(Box::new(expr), args), self.span_from(lo));
                }
                Tk::Dot => {
                    self.bump();
                    if self.eat_keyword(*kw::AWAIT) {
                        expr = Expr::new(ExprKind::Await(Box::new(expr)), self.span_from(lo));
                    } else {
                        let member = self.parse_member();
                        if self.check(&Tk::OpenParen) {
                            let args = self.parse_call_args();
                            expr = Expr::new(ExprKind::MethodCall(Box::new(expr), member, args), self.span_from(lo));
                        } else {
                            expr = Expr::new(ExprKind::Field(Box::new(expr), member), self.span_from(lo));
                        }
                    }
                }
                Tk::OpenBracket => {
                    self.bump();
                    let index = self.unrestricted(|p| p.parse_expr());
                    self.expect(&Tk::CloseBracket);
                    expr = Expr::new(ExprKind::Index(Box::new(expr), Box::new(index)), self.span_from(lo));
                }
                Tk::Question => {
                    self.bump();
                    expr = Expr::new(ExprKind::Try(Box::new(expr)), self.span_from(lo));
                }
                _ => break,
            }
        }
        expr
    }

    /// Parses the member after a `.`: an identifier (`foo.bar`) or a tuple index (`foo.0`,
    /// stored as an identifier whose name is the digit string).
    fn parse_member(&mut self) -> Ident {
        let lo = self.lo();
        if let Tk::Literal(lit) = self.cur().kind.clone() {
            self.bump();
            return Ident { name: lit.symbol, span: self.span_from(lo), is_raw: false };
        }
        self.parse_ident()
    }

    fn parse_call_args(&mut self) -> Vec<Expr> {
        self.expect(&Tk::OpenParen);
        let mut args = Vec::new();
        while !self.check(&Tk::CloseParen) && !self.at_eof() {
            let before = self.pos;
            args.push(self.unrestricted(|p| p.parse_expr()));
            if self.pos == before {
                self.bump();
            }
            if !self.eat(&Tk::Comma) {
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        args
    }

    fn parse_primary(&mut self) -> Expr {
        let lo = self.lo();
        match self.cur().kind.clone() {
            Tk::Literal(lit) => {
                self.bump();
                let span = self.span_from(lo);
                Expr::new(ExprKind::Lit(map_lit(&lit, span)), span)
            }
            Tk::Ident(a) if a == *kw::TRUE || a == *kw::FALSE => {
                self.bump();
                let span = self.span_from(lo);
                Expr::new(ExprKind::Lit(Lit { span, kind: LitKind::Bool, symbol: a, suffix: None }), span)
            }
            Tk::Ident(a) if a == *kw::IF => self.parse_if(),
            Tk::Ident(a) if a == *kw::LOOP => {
                self.bump();
                let block = self.parse_block();
                Expr::new(ExprKind::Loop(Box::new(block)), self.span_from(lo))
            }
            Tk::Ident(a) if a == *kw::WHILE => {
                self.bump();
                if self.eat_keyword(*kw::LET) {
                    let pat = self.parse_pat();
                    self.expect(&Tk::Eq);
                    let scrutinee = self.parse_cond_expr();
                    let block = self.parse_block();
                    Expr::new(
                        ExprKind::WhileLet(Box::new(pat), Box::new(scrutinee), Box::new(block)),
                        self.span_from(lo),
                    )
                } else {
                    let cond = self.parse_cond_expr();
                    let block = self.parse_block();
                    Expr::new(ExprKind::While(Box::new(cond), Box::new(block)), self.span_from(lo))
                }
            }
            Tk::Ident(a) if a == *kw::FOR => self.parse_for(),
            Tk::Ident(a) if a == *kw::MATCH => self.parse_match(),
            Tk::Ident(a) if a == *kw::RETURN => {
                self.bump();
                let value = self.parse_optional_expr_value();
                Expr::new(ExprKind::Return(value), self.span_from(lo))
            }
            Tk::Ident(a) if a == *kw::BREAK => {
                self.bump();
                let label = self.parse_opt_label();
                let value = self.parse_optional_expr_value();
                Expr::new(ExprKind::Break(label, value), self.span_from(lo))
            }
            Tk::Ident(a) if a == *kw::CONTINUE => {
                self.bump();
                let label = self.parse_opt_label();
                Expr::new(ExprKind::Continue(label), self.span_from(lo))
            }
            Tk::Lifetime(_) if matches!(self.peek_kind(1), Tk::Colon) => {
                let label = self.parse_opt_label().unwrap_or(Lifetime {
                    span: self.span_from(lo),
                    ident: Ident { name: Atom::new(""), span: self.span_from(lo), is_raw: false },
                });
                self.expect(&Tk::Colon);
                let inner = self.parse_primary();
                Expr::new(ExprKind::Labeled(label, Box::new(inner)), self.span_from(lo))
            }
            Tk::Ident(a) if a == *kw::MOVE => {
                self.bump();
                self.parse_closure(true)
            }
            Tk::Ident(a) if a == *kw::UNSAFE && matches!(self.peek_kind(1), Tk::OpenBrace) => {
                self.bump();
                let block = self.parse_block();
                Expr::new(ExprKind::Unsafe(Box::new(block)), self.span_from(lo))
            }
            Tk::Ident(a) if a == *kw::CONST && matches!(self.peek_kind(1), Tk::OpenBrace) => {
                self.bump();
                let block = self.parse_block();
                Expr::new(ExprKind::ConstBlock(Box::new(block)), self.span_from(lo))
            }
            Tk::Ident(a)
                if a == *kw::ASYNC
                    && (matches!(self.peek_kind(1), Tk::OpenBrace)
                        || matches!(self.peek_kind(1), Tk::Ident(m) if m == *kw::MOVE)) =>
            {
                self.bump();
                let is_move = self.eat_keyword(*kw::MOVE);
                let block = self.parse_block();
                Expr::new(ExprKind::AsyncBlock(is_move, Box::new(block)), self.span_from(lo))
            }
            Tk::Ident(_) | Tk::RawIdent(_) => {
                let path = self.parse_path(PathStyle::Expr);
                if self.check(&Tk::Not) {
                    self.bump(); // `!`
                    let (delim, tokens) = self.parse_mac_args();
                    Expr::new(
                        ExprKind::MacCall(Box::new(MacCall { path, delim, tokens })),
                        self.span_from(lo),
                    )
                } else if self.check(&Tk::OpenBrace) && !self.no_struct_literal {
                    self.parse_struct_literal(path, lo)
                } else {
                    Expr::new(ExprKind::Path(path), self.span_from(lo))
                }
            }
            Tk::Lt => {
                let path = self.parse_qpath(PathStyle::Expr);
                Expr::new(ExprKind::Path(path), self.span_from(lo))
            }
            Tk::Or | Tk::OrOr => self.parse_closure(false),
            Tk::OpenBrace => {
                let block = self.parse_block();
                Expr::new(ExprKind::Block(Box::new(block)), self.span_from(lo))
            }
            Tk::OpenParen => self.parse_paren_or_tuple(),
            Tk::OpenBracket => self.parse_array(),
            _ => {
                self.err_expected("an expression");
                Expr::new(ExprKind::Err, self.span_from(lo))
            }
        }
    }

    fn parse_paren_or_tuple(&mut self) -> Expr {
        let lo = self.lo();
        self.bump(); // `(`
        if self.eat(&Tk::CloseParen) {
            return Expr::new(ExprKind::Tuple(Vec::new()), self.span_from(lo)); // unit `()`
        }
        let mut elems = Vec::new();
        let trailing;
        loop {
            let before = self.pos;
            elems.push(self.unrestricted(|p| p.parse_expr()));
            if self.pos == before {
                self.bump();
            }
            if self.eat(&Tk::Comma) {
                if self.check(&Tk::CloseParen) {
                    trailing = true;
                    break;
                }
            } else {
                trailing = false;
                break;
            }
        }
        self.expect(&Tk::CloseParen);
        if elems.len() == 1 && !trailing {
            match elems.pop() {
                Some(inner) => Expr::new(ExprKind::Paren(Box::new(inner)), self.span_from(lo)),
                None => Expr::new(ExprKind::Err, self.span_from(lo)),
            }
        } else {
            Expr::new(ExprKind::Tuple(elems), self.span_from(lo))
        }
    }

    fn parse_array(&mut self) -> Expr {
        let lo = self.lo();
        self.bump(); // `[`
        if self.eat(&Tk::CloseBracket) {
            return Expr::new(ExprKind::Array(Vec::new()), self.span_from(lo));
        }
        let first = self.unrestricted(|p| p.parse_expr());
        if self.eat(&Tk::Semi) {
            let count = self.unrestricted(|p| p.parse_expr());
            self.expect(&Tk::CloseBracket);
            return Expr::new(ExprKind::Repeat(Box::new(first), Box::new(count)), self.span_from(lo));
        }
        let mut elems = vec![first];
        while self.eat(&Tk::Comma) {
            if self.check(&Tk::CloseBracket) {
                break;
            }
            let before = self.pos;
            elems.push(self.unrestricted(|p| p.parse_expr()));
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&Tk::CloseBracket);
        Expr::new(ExprKind::Array(elems), self.span_from(lo))
    }

    fn parse_closure(&mut self, is_move: bool) -> Expr {
        let lo = self.lo();
        let inputs = if self.eat(&Tk::OrOr) {
            Vec::new()
        } else {
            self.expect(&Tk::Or);
            let mut params = Vec::new();
            while !self.check(&Tk::Or) && !self.at_eof() {
                let before = self.pos;
                params.push(self.parse_closure_param());
                if self.pos == before {
                    self.bump();
                }
                if !self.eat(&Tk::Comma) {
                    break;
                }
            }
            self.expect(&Tk::Or);
            params
        };
        let output = if self.eat(&Tk::RArrow) { Some(self.parse_type()) } else { None };
        let body = self.parse_expr();
        Expr::new(
            ExprKind::Closure(Box::new(Closure { is_move, inputs, output, body: Box::new(body) })),
            self.span_from(lo),
        )
    }

    fn parse_closure_param(&mut self) -> ClosureParam {
        let lo = self.lo();
        // Closure params cannot have top-level or-patterns, so use the no-or pattern parser.
        let pat = self.parse_pat_no_or();
        let ty = if self.eat(&Tk::Colon) { Some(self.parse_type()) } else { None };
        ClosureParam { span: self.span_from(lo), pat, ty }
    }

    fn parse_if(&mut self) -> Expr {
        let lo = self.lo();
        self.eat_keyword(*kw::IF);
        if self.eat_keyword(*kw::LET) {
            let pat = self.parse_pat();
            self.expect(&Tk::Eq);
            let scrutinee = self.parse_cond_expr();
            let then = self.parse_block();
            let els = self.parse_else();
            return Expr::new(
                ExprKind::IfLet(Box::new(pat), Box::new(scrutinee), Box::new(then), els),
                self.span_from(lo),
            );
        }
        let cond = self.parse_cond_expr();
        let then = self.parse_block();
        let els = self.parse_else();
        Expr::new(ExprKind::If(Box::new(cond), Box::new(then), els), self.span_from(lo))
    }

    /// Parses an optional `else` branch (another `if`/`if let`, or a block).
    fn parse_else(&mut self) -> Option<Box<Expr>> {
        if !self.eat_keyword(*kw::ELSE) {
            return None;
        }
        if self.at_keyword(*kw::IF) {
            Some(Box::new(self.parse_if()))
        } else {
            let else_lo = self.lo();
            let block = self.parse_block();
            Some(Box::new(Expr::new(ExprKind::Block(Box::new(block)), self.span_from(else_lo))))
        }
    }

    /// Parses the optional value of a `return`/`break`: an expression unless the next token
    /// closes the surrounding construct.
    fn parse_optional_expr_value(&mut self) -> Option<Box<Expr>> {
        if self.starts_expr() { Some(Box::new(self.parse_expr())) } else { None }
    }

    fn starts_expr(&self) -> bool {
        !matches!(
            self.cur().kind,
            Tk::Semi | Tk::CloseBrace | Tk::CloseParen | Tk::CloseBracket | Tk::Comma | Tk::Eof
        )
    }

    /// Whether the cursor begins a nested item inside a block (so it should be parsed as an
    /// item statement, not an expression). `const {`/`unsafe {`/`async {` are block
    /// expressions, not items, and are excluded.
    fn at_item_in_block(&self) -> bool {
        let unambiguous = [
            *kw::FN, *kw::STRUCT, *kw::ENUM, *kw::TRAIT, *kw::IMPL, *kw::TYPE, *kw::STATIC, *kw::USE,
            *kw::MOD, *kw::PUB, *kw::EXTERN,
        ]
        .iter()
        .any(|&k| self.at_keyword(k));
        // `const NAME`/`const fn`, but not the `const { .. }` block expression.
        let const_item = self.at_keyword(*kw::CONST) && !matches!(self.peek_kind(1), Tk::OpenBrace);
        let macro_def = self.at_keyword(*kw::MACRO_RULES) && matches!(self.peek_kind(1), Tk::Not);
        // A run of `const`/`async`/`unsafe` qualifiers followed by `fn`/`trait`/`impl` is a
        // qualified item — distinguishing `async fn` (item) from `async { .. }` (expression).
        let qualified_item = {
            let mut n = 0;
            while matches!(self.peek_kind(n), Tk::Ident(a) if a == *kw::CONST || a == *kw::ASYNC || a == *kw::UNSAFE)
            {
                n += 1;
            }
            n > 0 && matches!(self.peek_kind(n), Tk::Ident(a) if a == *kw::FN || a == *kw::TRAIT || a == *kw::IMPL)
        };
        unambiguous || const_item || macro_def || qualified_item
    }

    fn at_block_like_expr(&self) -> bool {
        self.check(&Tk::OpenBrace)
            || self.at_keyword(*kw::IF)
            || self.at_keyword(*kw::LOOP)
            || self.at_keyword(*kw::WHILE)
            || self.at_keyword(*kw::FOR)
            || self.at_keyword(*kw::MATCH)
            || (self.at_keyword(*kw::UNSAFE) && matches!(self.peek_kind(1), Tk::OpenBrace))
            || (self.at_keyword(*kw::CONST) && matches!(self.peek_kind(1), Tk::OpenBrace))
            || (self.at_keyword(*kw::ASYNC) && matches!(self.peek_kind(1), Tk::OpenBrace))
            || (matches!(self.cur().kind, Tk::Lifetime(_)) && matches!(self.peek_kind(1), Tk::Colon))
    }

    fn parse_for(&mut self) -> Expr {
        let lo = self.lo();
        self.eat_keyword(*kw::FOR);
        let pat = self.parse_pat();
        self.eat_keyword(*kw::IN);
        let iter = self.parse_cond_expr();
        let body = self.parse_block();
        Expr::new(ExprKind::ForLoop(Box::new(pat), Box::new(iter), Box::new(body)), self.span_from(lo))
    }

    fn parse_match(&mut self) -> Expr {
        let lo = self.lo();
        self.eat_keyword(*kw::MATCH);
        let scrutinee = self.parse_cond_expr();
        self.expect(&Tk::OpenBrace);
        let mut arms = Vec::new();
        while !self.check(&Tk::CloseBrace) && !self.at_eof() {
            let before = self.pos;
            arms.push(self.parse_arm());
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&Tk::CloseBrace);
        Expr::new(ExprKind::Match(Box::new(scrutinee), arms), self.span_from(lo))
    }

    fn parse_arm(&mut self) -> Arm {
        let lo = self.lo();
        let attrs = self.parse_outer_attrs();
        let pat = self.parse_pat();
        let guard = if self.eat_keyword(*kw::IF) { Some(Box::new(self.parse_expr())) } else { None };
        self.expect(&Tk::FatArrow);
        // A block-like arm body is just that expression — it does not take postfix
        // operators, so a following `(`/`[` starts the next arm rather than a call/index.
        let body = if self.at_block_like_expr() { self.parse_primary() } else { self.parse_expr() };
        self.eat(&Tk::Comma); // optional arm separator
        Arm { span: self.span_from(lo), attrs, pat, guard, body: Box::new(body) }
    }

    fn peek_binop(&self) -> Option<BinOpKind> {
        Some(match self.cur().kind {
            Tk::Plus => BinOpKind::Add,
            Tk::Minus => BinOpKind::Sub,
            Tk::Star => BinOpKind::Mul,
            Tk::Slash => BinOpKind::Div,
            Tk::Percent => BinOpKind::Rem,
            Tk::AndAnd => BinOpKind::And,
            Tk::OrOr => BinOpKind::Or,
            Tk::Caret => BinOpKind::BitXor,
            Tk::And => BinOpKind::BitAnd,
            Tk::Or => BinOpKind::BitOr,
            Tk::Shl => BinOpKind::Shl,
            Tk::Shr => BinOpKind::Shr,
            Tk::EqEq => BinOpKind::Eq,
            Tk::Ne => BinOpKind::Ne,
            Tk::Lt => BinOpKind::Lt,
            Tk::Le => BinOpKind::Le,
            Tk::Gt => BinOpKind::Gt,
            Tk::Ge => BinOpKind::Ge,
            _ => return None,
        })
    }

    // ---- lookahead and recovery ------------------------------------------------------

    fn peek_kind(&self, n: usize) -> Tk {
        if n == 0 {
            return self.cur().kind.clone();
        }
        self.tokens.get(self.pos + n).or_else(|| self.tokens.last()).map_or(Tk::Eof, |t| t.kind.clone())
    }

    fn recover_to_item(&mut self) {
        while !self.at_eof() && !self.at_item_start() && !self.check(&Tk::CloseBrace) {
            self.bump();
        }
    }

    /// Skips a `[`-balanced token run (the `[` already consumed) through the matching `]`,
    /// returning the closing `]`'s low position (for capturing the enclosed text).
    fn skip_to_close_bracket(&mut self) -> BytePos {
        let mut depth = 1u32;
        while !self.at_eof() {
            match self.cur().kind {
                Tk::OpenBracket => depth += 1,
                Tk::CloseBracket => {
                    let close_lo = self.cur().span.lo;
                    depth -= 1;
                    self.bump();
                    if depth == 0 {
                        return close_lo;
                    }
                    continue;
                }
                _ => {}
            }
            self.bump();
        }
        self.prev_hi
    }

    fn skip_balanced(&mut self, open: &Tk, close: &Tk) {
        if !self.eat(open) {
            return;
        }
        let mut depth = 1u32;
        while !self.at_eof() {
            if self.check(open) {
                depth += 1;
            } else if self.check(close) {
                depth -= 1;
                self.bump();
                if depth == 0 {
                    return;
                }
                continue;
            }
            self.bump();
        }
    }
}

fn map_lit(lit: &LexLit, span: Span) -> Lit {
    let kind = match lit.kind {
        LexLitKind::Int => LitKind::Int,
        LexLitKind::Float => LitKind::Float,
        LexLitKind::Str => LitKind::Str,
        LexLitKind::Char => LitKind::Char,
        LexLitKind::Byte => LitKind::Byte,
        LexLitKind::ByteStr => LitKind::ByteStr,
        LexLitKind::CStr => LitKind::CStr,
        LexLitKind::Err => LitKind::Err,
    };
    Lit { span, kind, symbol: lit.symbol, suffix: lit.suffix }
}
