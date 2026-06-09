//! # ferrugo_codegen
//!
//! Emits valid, formatted Rust from the [`ferrugo_ast`] AST. Parenthesisation is driven by
//! the precedence tables in `ferrugo_ast`, so the printer inserts the *minimum* parentheses
//! needed to preserve the tree's structure — re-parsing the output yields the same AST.
//!
//! ```
//! use ferrugo_common::{DUMMY_SP, Atom};
//! use ferrugo_ast::{Expr, ExprKind, Lit, LitKind};
//! let one = Expr::new(ExprKind::Lit(Lit { span: DUMMY_SP, kind: LitKind::Int, symbol: Atom::new("1"), suffix: None }), DUMMY_SP);
//! assert_eq!(ferrugo_codegen::to_string(&one, &Default::default()), "1");
//! ```
//!
//! Layout is produced by a width-aware Oppen/Wadler pretty-printing engine ([`pp`]): node
//! emitters feed it boxes and breaks, and lines that exceed `max_width` wrap automatically
//! while short ones stay on a single line. Re-parsing the output always yields the same AST.

mod pp;

use ferrugo_ast::{
    Arm, AttrStyle, Attribute, Block, Closure, ClosureParam, ConstItem, Crate, EnumDef, Expr, ExprKind,
    ExternCrate, FieldDef, FieldExpr, FieldPat, Fn, ForeignMod, GenericArg, GenericArgs, GenericBound,
    GenericParam, GenericParamKind,
    Ident, ImplItem, Item, ItemKind, MacCall, MacDelim,
    Lifetime, Lit, LitKind, Local, ModItem, Param, Pat, PatKind, Path, PathSegment, SelfParam, StaticItem, Stmt,
    StmtKind,
    RangeLimits, StructDef, TraitItem, Type, TypeAlias, TypeKind, UnOp, UseTree, UseTreeKind, Variant,
    VariantData, Visibility, VisibilityKind, WhereBounded, WhereClause, WherePredicate, expr_precedence,
};
use ferrugo_ast::{PREC_CAST, PREC_PREFIX, PREC_UNAMBIGUOUS};
use ferrugo_common::{BytePos, Comment, CommentKind, Comments, DocStyle, SingleThreadedComments};

/// Printing configuration.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Spaces per indentation level.
    pub indent: usize,
    /// Target maximum line width (advisory until the width-aware engine lands).
    pub max_width: usize,
}

impl Default for Config {
    fn default() -> Config {
        Config { indent: 4, max_width: 100 }
    }
}

/// The result of emitting a node.
#[derive(Clone, Debug)]
pub struct EmitOutput {
    pub code: String,
}

/// The pretty-printing driver: a width-aware [`pp::Printer`] plus the comment side-table and
/// the active [`Config`]. Node emitters describe layout by opening boxes ([`cbox`](Printer::cbox)/
/// [`ibox`](Printer::ibox)), emitting [`word`](Printer::word)s, and placing breaks
/// ([`space`](Printer::space)/[`hardbreak`](Printer::hardbreak)); the engine decides which breaks
/// become newlines so lines stay within `max_width`.
pub struct Printer {
    pp: pp::Printer,
    config: Config,
    /// The comment side-table to re-emit, if any. Leading comments are drained as the
    /// nodes they precede are printed (keyed by node start position).
    comments: Option<SingleThreadedComments>,
}

impl Printer {
    /// Creates a printer with the given configuration.
    #[must_use]
    pub fn new(config: Config) -> Printer {
        Printer { pp: pp::Printer::new(config.max_width as isize), config, comments: None }
    }

    /// Creates a printer that re-emits the comments in `comments` as it prints.
    #[must_use]
    pub fn with_comments(config: Config, comments: SingleThreadedComments) -> Printer {
        Printer { pp: pp::Printer::new(config.max_width as isize), config, comments: Some(comments) }
    }

    /// Appends a string verbatim (it carries no internal break points).
    pub fn word(&mut self, s: &str) {
        self.pp.word(s.to_owned());
    }

    /// The configured indentation unit, in columns.
    fn indent_unit(&self) -> isize {
        self.config.indent as isize
    }

    /// Opens a consistent box indented one level when broken (all-or-nothing breaks): blocks,
    /// braced field lists, match arms.
    fn cbox(&mut self) {
        let n = self.indent_unit();
        self.pp.cbox(n);
    }

    /// Opens a consistent box with no extra indent of its own (offset 0). Used to enclose a
    /// signature so closing its `End` resolves the wrappable collapse boxes inside it before
    /// the body's hardbreaks reach the look-ahead buffer.
    fn cbox0(&mut self) {
        self.pp.cbox(0);
    }

    /// Closes the innermost open box.
    fn end(&mut self) {
        self.pp.end();
    }

    /// A break that is a single space when it fits, else a newline + indent.
    fn space(&mut self) {
        self.pp.space();
    }

    /// A break that is nothing when it fits, else a newline + indent.
    fn zerobreak(&mut self) {
        self.pp.zerobreak();
    }

    /// A break that always becomes a newline + indent (and forces its box to break).
    fn hardbreak(&mut self) {
        self.pp.hardbreak();
    }

    /// A zero-width break that out-dents one level — places a closing delimiter back at the
    /// box's outer indentation when the box breaks (nothing when it fits).
    fn dedent_break(&mut self) {
        let n = self.indent_unit();
        self.pp.break_offset(0, -n);
    }

    /// A break that is a single space when it fits, else a newline out-dented one level — used to
    /// place `where`/`{` back at the construct's base column when a signature box breaks.
    fn dedent_space(&mut self) {
        let n = self.indent_unit();
        self.pp.break_offset(1, -n);
    }

    /// Records a source mapping at the current output position. A no-op unless the `sourcemap`
    /// feature is enabled, so node emitters can mark boundaries unconditionally.
    fn map(&mut self, span: ferrugo_common::Span) {
        #[cfg(feature = "sourcemap")]
        self.pp.mark(span);
        #[cfg(not(feature = "sourcemap"))]
        let _ = span;
    }

    /// Consumes the printer, flushing buffered layout and returning the rendered output.
    #[must_use]
    pub fn finish(self) -> String {
        self.pp.eof()
    }

    /// Consumes the printer, returning the output and the recorded source mappings.
    #[cfg(feature = "sourcemap")]
    #[must_use]
    fn finish_mapped(self) -> (String, Vec<(u32, ferrugo_common::Span)>) {
        self.pp.eof_mapped()
    }
}

/// A node that can be pretty-printed.
pub trait Emit {
    /// Writes this node to `printer`.
    fn emit(&self, printer: &mut Printer);
}

macro_rules! impl_emit {
    ($($ty:ty => $f:ident),* $(,)?) => {
        $(impl Emit for $ty {
            fn emit(&self, printer: &mut Printer) { $f(self, printer); }
        })*
    };
}

impl_emit! {
    Crate => emit_crate,
    Item => emit_item,
    Expr => emit_expr,
    Stmt => emit_stmt,
    Block => emit_block,
    Type => emit_type,
    Pat => emit_pat,
    Path => emit_path,
    Ident => emit_ident,
}

/// Emits any node to a fresh `String`.
#[must_use]
pub fn to_string<T: Emit>(node: &T, config: &Config) -> String {
    let mut printer = Printer::new(*config);
    node.emit(&mut printer);
    printer.finish()
}

/// A single output-offset → source-span correspondence recorded during emission.
#[cfg(feature = "sourcemap")]
#[derive(Clone, Copy, Debug)]
pub struct Mapping {
    /// Byte offset into the emitted string.
    pub out: u32,
    /// The source span of the node emitted at that offset.
    pub src: ferrugo_common::Span,
}

/// The source map produced alongside [`to_string_mapped`]: node-boundary mappings in emit order.
#[cfg(feature = "sourcemap")]
#[derive(Clone, Debug, Default)]
pub struct SourceMap {
    pub mappings: Vec<Mapping>,
}

/// Emits `node`, additionally returning a [`SourceMap`] of output offsets to source spans
/// recorded at item/statement/expression boundaries. Requires the `sourcemap` feature.
#[cfg(feature = "sourcemap")]
#[must_use]
pub fn to_string_mapped<T: Emit>(node: &T, config: &Config) -> (String, SourceMap) {
    let mut printer = Printer::new(*config);
    node.emit(&mut printer);
    let (code, raw) = printer.finish_mapped();
    let mappings = raw.into_iter().map(|(out, src)| Mapping { out, src }).collect();
    (code, SourceMap { mappings })
}

/// Emits a whole crate, returning the formatted source.
#[must_use]
pub fn emit_file(krate: &Crate, config: &Config) -> EmitOutput {
    EmitOutput { code: to_string(krate, config) }
}

/// Emits a whole crate, re-emitting the comments from `comments` at their original
/// positions (keyed by node start). Suits formatting and round-tripping where comments
/// must be preserved.
#[must_use]
pub fn emit_file_with_comments(krate: &Crate, config: &Config, comments: SingleThreadedComments) -> EmitOutput {
    let mut printer = Printer::with_comments(*config, comments);
    emit_crate(krate, &mut printer);
    EmitOutput { code: printer.finish() }
}

/// Drains and emits the leading comments recorded at `pos`, each on its own line.
fn emit_leading_comments(pos: BytePos, p: &mut Printer) {
    let list = p.comments.as_ref().and_then(|c| c.take_leading(pos));
    if let Some(list) = list {
        for comment in list {
            emit_comment_text(&comment, p);
            p.hardbreak();
        }
    }
}

/// Drains and emits the trailing comments recorded at `pos`, inline after the just-emitted
/// node and before the next line break, as ` // text` / ` /* text */`.
fn emit_trailing_comments(pos: BytePos, p: &mut Printer) {
    let list = p.comments.as_ref().and_then(|c| c.take_trailing(pos));
    if let Some(list) = list {
        for comment in list {
            p.word(" ");
            emit_comment_text(&comment, p);
        }
    }
}

fn emit_comment_text(comment: &Comment, p: &mut Printer) {
    let opener = match (comment.kind, comment.doc) {
        (CommentKind::Line, DocStyle::None) => "//",
        (CommentKind::Line, DocStyle::Outer) => "///",
        (CommentKind::Line, DocStyle::Inner) => "//!",
        (CommentKind::Block, DocStyle::None) => "/*",
        (CommentKind::Block, DocStyle::Outer) => "/**",
        (CommentKind::Block, DocStyle::Inner) => "/*!",
    };
    p.word(opener);
    p.word(comment.text.as_str());
    if comment.kind == CommentKind::Block {
        p.word("*/");
    }
}

fn emit_crate(krate: &Crate, p: &mut Printer) {
    for attr in &krate.attrs {
        emit_attr(attr, p);
        p.hardbreak();
    }
    for (i, item) in krate.items.iter().enumerate() {
        if i > 0 {
            // A blank line between top-level items (two breaks: one ends the line, one is blank).
            p.hardbreak();
            p.hardbreak();
        }
        emit_leading_comments(item.span.lo, p);
        emit_item(item, p);
        emit_trailing_comments(item.span.hi, p);
    }
    p.hardbreak();
}

fn emit_item(item: &Item, p: &mut Printer) {
    p.map(item.span);
    for attr in &item.attrs {
        emit_attr(attr, p);
        p.hardbreak();
    }
    emit_visibility(&item.vis, p);
    match &item.kind {
        ItemKind::Fn(f) => emit_fn(f, p),
        ItemKind::Struct(s) => emit_struct(s, p),
        ItemKind::Enum(e) => emit_enum(e, p),
        ItemKind::TypeAlias(t) => emit_type_alias(t, p),
        ItemKind::Const(c) => emit_const(c, p),
        ItemKind::Static(s) => emit_static(s, p),
        ItemKind::Use(u) => {
            p.word("use ");
            emit_use_tree(u, p);
            p.word(";");
        }
        ItemKind::Mod(m) => emit_mod(m, p),
        ItemKind::Impl(i) => emit_impl(i, p),
        ItemKind::Trait(t) => emit_trait(t, p),
        ItemKind::ForeignMod(fm) => emit_foreign_mod(fm, p),
        ItemKind::ExternCrate(ec) => emit_extern_crate(ec, p),
        ItemKind::MacCall(mac) => {
            emit_mac_call(mac, p);
            if !matches!(mac.delim, MacDelim::Brace) {
                p.word(";");
            }
        }
        ItemKind::MacroDef(def) => {
            p.word("macro_rules! ");
            emit_ident(&def.ident, p);
            p.word(" ");
            let (open, close) = mac_delims(def.delim);
            p.word(open);
            p.word(def.tokens.as_str());
            p.word(close);
            if !matches!(def.delim, MacDelim::Brace) {
                p.word(";");
            }
        }
        ItemKind::Err => p.word("/* error */"),
    }
}

fn mac_delims(delim: MacDelim) -> (&'static str, &'static str) {
    match delim {
        MacDelim::Paren => ("(", ")"),
        MacDelim::Bracket => ("[", "]"),
        MacDelim::Brace => ("{", "}"),
    }
}

fn emit_impl(i: &ImplItem, p: &mut Printer) {
    emit_head_signature(
        p,
        |p| {
            if i.is_unsafe {
                p.word("unsafe ");
            }
            p.word("impl");
            emit_generic_params(&i.generics.params, p);
            p.word(" ");
            if let Some(trait_) = &i.trait_ {
                emit_type(trait_, p);
                p.word(" for ");
            }
            emit_type(&i.self_ty, p);
        },
        i.generics.where_clause.as_ref(),
        i.items.is_empty(),
        |p| emit_items_content(&i.items, p),
    );
}

fn emit_trait(t: &TraitItem, p: &mut Printer) {
    emit_head_signature(
        p,
        |p| {
            if t.is_unsafe {
                p.word("unsafe ");
            }
            p.word("trait ");
            emit_ident(&t.ident, p);
            emit_generic_params(&t.generics.params, p);
            if !t.bounds.is_empty() {
                p.word(": ");
                emit_bounds(&t.bounds, p);
            }
        },
        t.generics.where_clause.as_ref(),
        t.items.is_empty(),
        |p| emit_items_content(&t.items, p),
    );
}

/// Emits a brace-delimited item list (the body of a module or foreign block), one item per line
/// with a blank line between them. (`impl`/`trait` bodies go through [`emit_head_signature`] +
/// [`emit_items_content`] so their signature boxes resolve before the body's hardbreaks.)
fn emit_braced_items(items: &[Item], p: &mut Printer) {
    if items.is_empty() {
        p.word(" {}");
        return;
    }
    p.word(" {");
    p.cbox();
    emit_items_content(items, p);
    p.end();
    p.hardbreak();
    p.word("}");
}

/// Emits item-list body content — each item hardbreak-led with a blank line between — *without*
/// opening a box. The caller supplies the enclosing box (a module/foreign `cbox`, or the head
/// box of an `impl`/`trait`).
fn emit_items_content(items: &[Item], p: &mut Printer) {
    for (i, item) in items.iter().enumerate() {
        // A blank line between items (the extra break renders an empty line).
        if i > 0 {
            p.hardbreak();
        }
        p.hardbreak();
        emit_leading_comments(item.span.lo, p);
        emit_item(item, p);
        emit_trailing_comments(item.span.hi, p);
    }
}

fn emit_self_param(recv: &SelfParam, p: &mut Printer) {
    if let Some(lifetime) = &recv.reference {
        p.word("&");
        if let Some(lt) = lifetime {
            emit_lifetime(lt, p);
            p.word(" ");
        }
    }
    if recv.is_mut {
        p.word("mut ");
    }
    p.word("self");
}

fn emit_struct(s: &StructDef, p: &mut Printer) {
    p.word("struct ");
    emit_ident(&s.ident, p);
    // Struct/enum/type-alias have no head box to indent a wrapped `<…>`, so their generics stay
    // inline (wrapping these is out of scope and would land at the wrong column).
    emit_generic_params_inner(&s.generics.params, false, p);
    match &s.body {
        VariantData::Unit => {
            emit_where(s.generics.where_clause.as_ref(), p);
            p.word(";");
        }
        VariantData::Tuple(fields) => {
            emit_tuple_fields(fields, p);
            emit_where(s.generics.where_clause.as_ref(), p);
            p.word(";");
        }
        VariantData::Named(fields) => {
            emit_where(s.generics.where_clause.as_ref(), p);
            p.word(" ");
            emit_named_fields(fields, p);
        }
    }
}

fn emit_named_fields(fields: &[FieldDef], p: &mut Printer) {
    if fields.is_empty() {
        p.word("{}");
        return;
    }
    p.word("{");
    p.cbox();
    for field in fields {
        p.hardbreak();
        emit_field(field, p);
        p.word(",");
    }
    p.end();
    p.hardbreak();
    p.word("}");
}

fn emit_tuple_fields(fields: &[FieldDef], p: &mut Printer) {
    p.word("(");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            p.word(", ");
        }
        emit_field(field, p);
    }
    p.word(")");
}

fn emit_field(field: &FieldDef, p: &mut Printer) {
    emit_inline_attrs(&field.attrs, p);
    emit_visibility(&field.vis, p);
    if let Some(ident) = &field.ident {
        emit_ident(ident, p);
        p.word(": ");
    }
    emit_type(&field.ty, p);
}

fn emit_enum(e: &EnumDef, p: &mut Printer) {
    p.word("enum ");
    emit_ident(&e.ident, p);
    emit_generic_params_inner(&e.generics.params, false, p);
    emit_where(e.generics.where_clause.as_ref(), p);
    if e.variants.is_empty() {
        p.word(" {}");
        return;
    }
    p.word(" {");
    p.cbox();
    for variant in &e.variants {
        p.hardbreak();
        emit_variant(variant, p);
        p.word(",");
    }
    p.end();
    p.hardbreak();
    p.word("}");
}

fn emit_inline_attrs(attrs: &[Attribute], p: &mut Printer) {
    for attr in attrs {
        emit_attr(attr, p);
        p.word(" ");
    }
}

fn emit_variant(variant: &Variant, p: &mut Printer) {
    emit_inline_attrs(&variant.attrs, p);
    emit_ident(&variant.ident, p);
    match &variant.body {
        VariantData::Unit => {}
        VariantData::Tuple(fields) => emit_tuple_fields(fields, p),
        VariantData::Named(fields) => {
            p.word(" ");
            emit_named_fields(fields, p);
        }
    }
    if let Some(disc) = &variant.disc {
        p.word(" = ");
        emit_expr(disc, p);
    }
}

fn emit_type_alias(t: &TypeAlias, p: &mut Printer) {
    p.word("type ");
    emit_ident(&t.ident, p);
    emit_generic_params_inner(&t.generics.params, false, p);
    emit_where(t.generics.where_clause.as_ref(), p);
    if let Some(ty) = &t.ty {
        p.word(" = ");
        emit_type(ty, p);
    }
    p.word(";");
}

fn emit_const(c: &ConstItem, p: &mut Printer) {
    p.word("const ");
    emit_ident(&c.ident, p);
    p.word(": ");
    emit_type(&c.ty, p);
    if let Some(expr) = &c.expr {
        p.word(" = ");
        emit_expr(expr, p);
    }
    p.word(";");
}

fn emit_static(s: &StaticItem, p: &mut Printer) {
    p.word("static ");
    if s.is_mut {
        p.word("mut ");
    }
    emit_ident(&s.ident, p);
    p.word(": ");
    emit_type(&s.ty, p);
    if let Some(expr) = &s.expr {
        p.word(" = ");
        emit_expr(expr, p);
    }
    p.word(";");
}

fn emit_foreign_mod(fm: &ForeignMod, p: &mut Printer) {
    p.word("extern");
    if let Some(abi) = &fm.abi {
        if !abi.as_str().is_empty() {
            p.word(" \"");
            p.word(abi.as_str());
            p.word("\"");
        }
    }
    emit_braced_items(&fm.items, p);
}

fn emit_extern_crate(ec: &ExternCrate, p: &mut Printer) {
    p.word("extern crate ");
    emit_ident(&ec.ident, p);
    if let Some(rename) = &ec.rename {
        p.word(" as ");
        emit_ident(rename, p);
    }
    p.word(";");
}

fn emit_mod(m: &ModItem, p: &mut Printer) {
    p.word("mod ");
    emit_ident(&m.ident, p);
    match &m.items {
        None => p.word(";"),
        Some(items) => emit_braced_items(items, p),
    }
}

fn emit_use_tree(tree: &UseTree, p: &mut Printer) {
    emit_path(&tree.prefix, p);
    let has_prefix = !tree.prefix.segments.is_empty();
    match &tree.kind {
        UseTreeKind::Simple(alias) => {
            if let Some(alias) = alias {
                p.word(" as ");
                emit_ident(alias, p);
            }
        }
        UseTreeKind::Glob => {
            if has_prefix {
                p.word("::");
            }
            p.word("*");
        }
        UseTreeKind::Nested(trees) => {
            if has_prefix {
                p.word("::");
            }
            p.word("{");
            for (i, sub) in trees.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_use_tree(sub, p);
            }
            p.word("}");
        }
    }
}

fn emit_visibility(vis: &Visibility, p: &mut Printer) {
    match vis.kind {
        VisibilityKind::Public => p.word("pub "),
        VisibilityKind::Inherited => {}
    }
}

fn emit_attr(attr: &Attribute, p: &mut Printer) {
    match attr.style {
        AttrStyle::Outer => p.word("#["),
        AttrStyle::Inner => p.word("#!["),
    }
    emit_path(&attr.path, p);
    if let Some(args) = &attr.args {
        p.word(args.as_str());
    }
    p.word("]");
}

fn emit_fn(f: &Fn, p: &mut Printer) {
    // A block-bodied fn nests its signature in a head box (see `emit_head_signature`): the
    // signature box closes right after `{`, which resolves its wrappable collapse boxes before
    // the body's hardbreaks reach the look-ahead buffer. A braceless fn declaration has no
    // hardbreak to overflow that buffer, so its signature box can close normally.
    match &f.body {
        Some(body) => emit_head_signature(
            p,
            |p| emit_fn_sig(f, p),
            f.generics.where_clause.as_ref(),
            body.stmts.is_empty(),
            |p| emit_block_stmts(body, p),
        ),
        None => {
            // A braceless declaration has no head box, so its own box supplies the one-level
            // indent for wrapped params/generics (offset = indent); short decls stay inline.
            p.cbox();
            emit_fn_sig(f, p);
            emit_where(f.generics.where_clause.as_ref(), p);
            p.word(";");
            p.end();
        }
    }
}

/// Emits a block-bodied item as a head box enclosing the signature, structured so the signature
/// box closes (the depth bump) before any body hardbreak overflows the look-ahead buffer.
///
/// Layout for `sig where { content }`:
/// * a HEAD box (offset = one indent) gives the body content its indentation;
/// * a SIGNATURE box (offset 0) holds `sig` (modifiers/name/generics/params/return type) and
///   closes right after the return type — that close finalises the wrappable generic/param
///   boxes *before* the where-clause or body can overflow the look-ahead buffer, so those boxes
///   break only on their own width, never on the width of what follows them;
/// * a WHERE/BRACE box (offset 0) then holds the `where` clause and the opening `{`. It stays
///   inline (` where A: X {`, or just ` {`) when it fits, and otherwise breaks consistently:
///   `where` and `{` out-dent to the base column, each predicate sits on its own line at one
///   indent. Keeping the brace in this box is what lets `{` follow the signature on a wide
///   where-clause without being pulled onto its own line in the common (fitting) case;
/// * `content` emits hardbreak-led items *inside* the HEAD box (no new box);
/// * a dedent break returns to the base indent for the closing `}`.
///
/// An empty body prints ` {}` with no hardbreak path.
fn emit_head_signature(
    p: &mut Printer,
    sig: impl FnOnce(&mut Printer),
    where_clause: Option<&WhereClause>,
    is_empty: bool,
    content: impl FnOnce(&mut Printer),
) {
    p.cbox();
    p.cbox0();
    sig(p);
    p.end();
    if is_empty {
        emit_head_where(where_clause, p);
        p.word(" {}");
        p.end();
        return;
    }
    p.cbox0();
    emit_head_where(where_clause, p);
    p.dedent_space();
    p.word("{");
    p.end();
    content(p);
    p.dedent_break();
    p.word("}");
    p.end();
}

/// Emits the `where` clause inside a head item's WHERE/BRACE box: a leading break that out-dents
/// `where` to the base column, then each predicate on its own line at one indent when the box
/// breaks (inline `where A: X, B: Y` when it fits). Emits nothing when there is no clause.
fn emit_head_where(where_clause: Option<&WhereClause>, p: &mut Printer) {
    let Some(wc) = where_clause else { return };
    if wc.predicates.is_empty() {
        return;
    }
    p.dedent_space();
    p.word("where");
    p.space();
    for (i, pred) in wc.predicates.iter().enumerate() {
        if i > 0 {
            p.word(",");
            p.space();
        }
        emit_where_predicate(pred, p);
    }
}

/// Emits a block's statements (with leading/trailing comments), each hardbreak-led, *without*
/// opening a box — the caller's head box supplies the indentation. Used for fn bodies under
/// [`emit_head_signature`].
fn emit_block_stmts(block: &Block, p: &mut Printer) {
    for stmt in &block.stmts {
        p.hardbreak();
        emit_leading_comments(stmt.span.lo, p);
        emit_stmt(stmt, p);
        emit_trailing_comments(stmt.span.hi, p);
    }
}

/// Emits a fn signature up to the return type (modifiers, `fn name`, generics, the parameter
/// list, return type) — but *not* the where-clause, which the caller emits after this box
/// closes so a wide where-clause cannot force the parameter list to wrap.
fn emit_fn_sig(f: &Fn, p: &mut Printer) {
    if f.is_const {
        p.word("const ");
    }
    if f.is_async {
        p.word("async ");
    }
    if f.is_unsafe {
        p.word("unsafe ");
    }
    if let Some(abi) = &f.abi {
        p.word("extern ");
        if !abi.as_str().is_empty() {
            p.word("\"");
            p.word(abi.as_str());
            p.word("\" ");
        }
    }
    p.word("fn ");
    emit_ident(&f.ident, p);
    emit_generic_params(&f.generics.params, p);
    emit_fn_params(f, p);
    if let Some(output) = &f.output {
        p.word(" -> ");
        emit_type(output, p);
    }
}

/// Emits the `(…)` parameter list, wrapping one parameter per line when the signature exceeds
/// `max_width`. The optional `self` receiver is the first element.
fn emit_fn_params(f: &Fn, p: &mut Printer) {
    // An empty list prints `()` with no breakable box, so a long fn name alone can never force a
    // blank line between the parentheses.
    if f.receiver.is_none() && f.inputs.is_empty() {
        p.word("()");
        return;
    }
    p.word("(");
    p.cbox0();
    p.zerobreak();
    let mut first = true;
    if let Some(recv) = &f.receiver {
        emit_self_param(recv, p);
        first = false;
    }
    for param in &f.inputs {
        if !first {
            p.word(",");
            p.space();
        }
        first = false;
        emit_param(param, p);
    }
    p.dedent_break();
    p.end();
    p.word(")");
}

fn emit_lifetime(lt: &Lifetime, p: &mut Printer) {
    p.word("'");
    p.word(lt.ident.name.as_str());
}

/// Emits a `<…>` generic-parameter list. When `wrap` is set, the list is a collapse box that
/// breaks one parameter per line if the construct exceeds `max_width`; otherwise the list is
/// emitted inline with hard `, ` separators (used inside `for<'a>` binders, which never wrap).
fn emit_generic_params_inner(params: &[GenericParam], wrap: bool, p: &mut Printer) {
    if params.is_empty() {
        return;
    }
    p.word("<");
    if wrap {
        p.cbox0();
        p.zerobreak();
    }
    for (i, param) in params.iter().enumerate() {
        if i > 0 {
            if wrap {
                p.word(",");
                p.space();
            } else {
                p.word(", ");
            }
        }
        emit_generic_param(param, p);
    }
    if wrap {
        p.dedent_break();
        p.end();
    }
    p.word(">");
}

fn emit_generic_param(param: &GenericParam, p: &mut Printer) {
    match &param.kind {
        GenericParamKind::Lifetime(lt) => emit_lifetime(lt, p),
        GenericParamKind::Type(ident) => emit_ident(ident, p),
        GenericParamKind::Const(ident, ty) => {
            p.word("const ");
            emit_ident(ident, p);
            p.word(": ");
            emit_type(ty, p);
        }
    }
    if !param.bounds.is_empty() {
        p.word(": ");
        emit_bounds(&param.bounds, p);
    }
}

/// Emits a wrappable `<…>` generic-parameter list (one parameter per line when wide).
fn emit_generic_params(params: &[GenericParam], p: &mut Printer) {
    emit_generic_params_inner(params, true, p);
}

fn emit_bounds(bounds: &[GenericBound], p: &mut Printer) {
    for (i, bound) in bounds.iter().enumerate() {
        if i > 0 {
            p.word(" + ");
        }
        match bound {
            GenericBound::Trait(maybe, binder, path) => {
                emit_for_binder(binder, p);
                if *maybe {
                    p.word("?");
                }
                emit_path(path, p);
            }
            GenericBound::Outlives(lt) => emit_lifetime(lt, p),
        }
    }
}

/// Emits a higher-ranked binder `for<'a> ` (with the trailing space), or nothing when empty.
fn emit_for_binder(params: &[GenericParam], p: &mut Printer) {
    if params.is_empty() {
        return;
    }
    p.word("for");
    emit_generic_params_inner(params, false, p);
    p.word(" ");
}

/// Emits an inline `where` clause ` where A: X, B: Y` with hard `, ` separators. Used for items
/// without a head box (struct/enum/type-alias and braceless fn declarations); fn/impl/trait
/// block bodies wrap their where-clause through [`emit_head_where`] instead.
fn emit_where(where_clause: Option<&WhereClause>, p: &mut Printer) {
    let Some(wc) = where_clause else { return };
    if wc.predicates.is_empty() {
        return;
    }
    p.word(" where ");
    for (i, pred) in wc.predicates.iter().enumerate() {
        if i > 0 {
            p.word(", ");
        }
        emit_where_predicate(pred, p);
    }
}

fn emit_where_predicate(pred: &WherePredicate, p: &mut Printer) {
    match &pred.bounded {
        WhereBounded::Type(ty) => emit_type(ty, p),
        WhereBounded::Lifetime(lt) => emit_lifetime(lt, p),
    }
    p.word(": ");
    emit_bounds(&pred.bounds, p);
}

fn emit_param(param: &Param, p: &mut Printer) {
    emit_pat(&param.pat, p);
    p.word(": ");
    emit_type(&param.ty, p);
}

fn emit_block(block: &Block, p: &mut Printer) {
    if block.stmts.is_empty() {
        p.word("{}");
        return;
    }
    p.word("{");
    p.cbox();
    for stmt in &block.stmts {
        p.hardbreak();
        emit_leading_comments(stmt.span.lo, p);
        emit_stmt(stmt, p);
        emit_trailing_comments(stmt.span.hi, p);
    }
    p.end();
    p.hardbreak();
    p.word("}");
}

fn emit_stmt(stmt: &Stmt, p: &mut Printer) {
    p.map(stmt.span);
    emit_inline_attrs(&stmt.attrs, p);
    match &stmt.kind {
        StmtKind::Local(local) => emit_local(local, p),
        StmtKind::Item(item) => emit_item(item, p),
        StmtKind::Expr(expr) => emit_expr(expr, p),
        StmtKind::Semi(expr) => {
            emit_expr(expr, p);
            p.word(";");
        }
        StmtKind::Empty => p.word(";"),
    }
}

fn emit_local(local: &Local, p: &mut Printer) {
    p.word("let ");
    emit_pat(&local.pat, p);
    if let Some(ty) = &local.ty {
        p.word(": ");
        emit_type(ty, p);
    }
    if let Some(init) = &local.init {
        p.word(" = ");
        emit_expr(init, p);
    }
    if let Some(else_block) = &local.else_block {
        p.word(" else ");
        emit_block(else_block, p);
    }
    p.word(";");
}

fn emit_match(scrutinee: &Expr, arms: &[Arm], p: &mut Printer) {
    p.word("match ");
    emit_expr(scrutinee, p);
    if arms.is_empty() {
        p.word(" {}");
        return;
    }
    p.word(" {");
    p.cbox();
    for arm in arms {
        p.hardbreak();
        emit_arm(arm, p);
    }
    p.end();
    p.hardbreak();
    p.word("}");
}

fn emit_arm(arm: &Arm, p: &mut Printer) {
    emit_inline_attrs(&arm.attrs, p);
    emit_pat(&arm.pat, p);
    if let Some(guard) = &arm.guard {
        p.word(" if ");
        emit_expr(guard, p);
    }
    p.word(" => ");
    emit_expr(&arm.body, p);
    p.word(",");
}

fn emit_pat(pat: &Pat, p: &mut Printer) {
    match &pat.kind {
        PatKind::Ident(mode, ident, sub) => {
            if mode.by_ref {
                p.word("ref ");
            }
            if mode.mutable {
                p.word("mut ");
            }
            emit_ident(ident, p);
            if let Some(sub) = sub {
                p.word(" @ ");
                emit_pat(sub, p);
            }
        }
        PatKind::Wild | PatKind::Err => p.word("_"),
        PatKind::Rest => p.word(".."),
        PatKind::Lit(expr) => emit_expr(expr, p),
        PatKind::Path(path) => emit_path(path, p),
        PatKind::TupleStruct(path, elems) => {
            emit_path(path, p);
            emit_pat_seq("(", elems, ")", p);
        }
        PatKind::Struct(path, fields, rest) => {
            emit_path(path, p);
            p.word(" {");
            for (i, field) in fields.iter().enumerate() {
                if i > 0 {
                    p.word(",");
                }
                p.word(" ");
                emit_field_pat(field, p);
            }
            if *rest {
                if !fields.is_empty() {
                    p.word(",");
                }
                p.word(" ..");
            }
            p.word(" }");
        }
        PatKind::Tuple(elems) => {
            p.word("(");
            for (i, elem) in elems.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_pat(elem, p);
            }
            if elems.len() == 1 {
                p.word(",");
            }
            p.word(")");
        }
        PatKind::Slice(elems) => emit_pat_seq("[", elems, "]", p),
        PatKind::Range(lo, hi, limits) => {
            if let Some(lo) = lo {
                emit_expr(lo, p);
            }
            p.word(match limits {
                RangeLimits::HalfOpen => "..",
                RangeLimits::Closed => "..=",
            });
            if let Some(hi) = hi {
                emit_expr(hi, p);
            }
        }
        PatKind::Ref(is_mut, inner) => {
            p.word(if *is_mut { "&mut " } else { "&" });
            emit_pat(inner, p);
        }
        PatKind::Or(pats) => {
            for (i, sub) in pats.iter().enumerate() {
                if i > 0 {
                    p.word(" | ");
                }
                emit_pat(sub, p);
            }
        }
    }
}

fn emit_pat_seq(open: &str, pats: &[Pat], close: &str, p: &mut Printer) {
    p.word(open);
    for (i, pat) in pats.iter().enumerate() {
        if i > 0 {
            p.word(", ");
        }
        emit_pat(pat, p);
    }
    p.word(close);
}

fn emit_field_pat(field: &FieldPat, p: &mut Printer) {
    if field.shorthand {
        emit_ident(&field.ident, p);
    } else {
        emit_ident(&field.ident, p);
        p.word(": ");
        emit_pat(&field.pat, p);
    }
}

fn emit_type(ty: &Type, p: &mut Printer) {
    match &ty.kind {
        TypeKind::Path(path) => emit_path(path, p),
        TypeKind::Tuple(elems) => {
            p.word("(");
            for (i, elem) in elems.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_type(elem, p);
            }
            // A one-element tuple needs a trailing comma to stay a tuple.
            if elems.len() == 1 {
                p.word(",");
            }
            p.word(")");
        }
        TypeKind::Ref(lifetime, is_mut, inner) => {
            p.word("&");
            if let Some(lt) = lifetime {
                emit_lifetime(lt, p);
                p.word(" ");
            }
            if *is_mut {
                p.word("mut ");
            }
            emit_type(inner, p);
        }
        TypeKind::Ptr(is_mut, inner) => {
            p.word(if *is_mut { "*mut " } else { "*const " });
            emit_type(inner, p);
        }
        TypeKind::Slice(inner) => {
            p.word("[");
            emit_type(inner, p);
            p.word("]");
        }
        TypeKind::Array(inner, len) => {
            p.word("[");
            emit_type(inner, p);
            p.word("; ");
            emit_expr(len, p);
            p.word("]");
        }
        TypeKind::TraitObject(bounds) => {
            p.word("dyn ");
            emit_bounds(bounds, p);
        }
        TypeKind::ImplTrait(bounds) => {
            p.word("impl ");
            emit_bounds(bounds, p);
        }
        TypeKind::BareFn(binder, inputs, output) => {
            emit_for_binder(binder, p);
            p.word("fn(");
            for (i, input) in inputs.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_type(input, p);
            }
            p.word(")");
            if let Some(output) = output {
                p.word(" -> ");
                emit_type(output, p);
            }
        }
        TypeKind::Infer | TypeKind::Err => p.word("_"),
        TypeKind::Never => p.word("!"),
    }
}

fn emit_path(path: &Path, p: &mut Printer) {
    let Some(qself) = &path.qself else {
        emit_path_segments(&path.segments, p);
        return;
    };
    // A qualified path: `<Ty as Trait::seg..>::tail` (or bare `<Ty>::tail`).
    let split = qself.position.min(path.segments.len());
    let (trait_segs, tail_segs) = path.segments.split_at(split);
    p.word("<");
    emit_type(&qself.ty, p);
    if !trait_segs.is_empty() {
        p.word(" as ");
        emit_path_segments(trait_segs, p);
    }
    p.word(">");
    for segment in tail_segs {
        p.word("::");
        emit_path_segment(segment, p);
    }
}

fn emit_path_segments(segments: &[PathSegment], p: &mut Printer) {
    for (i, segment) in segments.iter().enumerate() {
        if i > 0 {
            p.word("::");
        }
        emit_path_segment(segment, p);
    }
}

fn emit_path_segment(segment: &PathSegment, p: &mut Printer) {
    emit_ident(&segment.ident, p);
    if let Some(args) = &segment.args {
        emit_generic_args(args, p);
    }
}

fn emit_generic_args(args: &GenericArgs, p: &mut Printer) {
    match args {
        GenericArgs::Angle { args, turbofish } => {
            if *turbofish {
                p.word("::");
            }
            p.word("<");
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_generic_arg(arg, p);
            }
            p.word(">");
        }
        GenericArgs::Parenthesized { inputs, output } => {
            p.word("(");
            for (i, input) in inputs.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_type(input, p);
            }
            p.word(")");
            if let Some(output) = output {
                p.word(" -> ");
                emit_type(output, p);
            }
        }
    }
}

fn emit_generic_arg(arg: &GenericArg, p: &mut Printer) {
    match arg {
        GenericArg::Type(ty) => emit_type(ty, p),
        GenericArg::Lifetime(lt) => emit_lifetime(lt, p),
        GenericArg::Const(expr) => {
            // A literal const argument prints bare; anything else is braced.
            if matches!(expr.kind, ExprKind::Lit(_)) {
                emit_expr(expr, p);
            } else {
                p.word("{ ");
                emit_expr(expr, p);
                p.word(" }");
            }
        }
        GenericArg::Binding(ident, ty) => {
            emit_ident(ident, p);
            p.word(" = ");
            emit_type(ty, p);
        }
    }
}

fn emit_ident(ident: &Ident, p: &mut Printer) {
    if ident.is_raw {
        p.word("r#");
    }
    p.word(ident.name.as_str());
}

fn emit_expr(expr: &Expr, p: &mut Printer) {
    p.map(expr.span);
    match &expr.kind {
        ExprKind::Lit(lit) => emit_lit(lit, p),
        ExprKind::Path(path) => emit_path(path, p),
        ExprKind::Binary(op, lhs, rhs) => {
            let prec = op.node.precedence();
            emit_operand(lhs, prec, false, p);
            p.word(" ");
            p.word(op.node.as_str());
            p.word(" ");
            emit_operand(rhs, prec, true, p);
        }
        ExprKind::Unary(op, operand) => emit_unary(op, operand, p),
        ExprKind::Ref(is_mut, operand) => {
            p.word(if *is_mut { "&mut " } else { "&" });
            if expr_precedence(operand) < PREC_PREFIX {
                p.word("(");
                emit_expr(operand, p);
                p.word(")");
            } else {
                emit_expr(operand, p);
            }
        }
        ExprKind::Call(callee, args) => {
            emit_callee(callee, p);
            emit_args(args, p);
        }
        ExprKind::MethodCall(receiver, method, args) => {
            emit_callee(receiver, p);
            p.word(".");
            emit_ident(method, p);
            emit_args(args, p);
        }
        ExprKind::Field(receiver, member) => {
            emit_callee(receiver, p);
            p.word(".");
            emit_ident(member, p);
        }
        ExprKind::Index(receiver, index) => {
            emit_callee(receiver, p);
            p.word("[");
            emit_expr(index, p);
            p.word("]");
        }
        ExprKind::If(cond, then, els) => emit_if(cond, then, els.as_deref(), p),
        ExprKind::IfLet(pat, scrutinee, then, els) => {
            p.word("if let ");
            emit_pat(pat, p);
            p.word(" = ");
            emit_expr(scrutinee, p);
            p.word(" ");
            emit_block(then, p);
            if let Some(else_expr) = els {
                p.word(" else ");
                emit_expr(else_expr, p);
            }
        }
        ExprKind::WhileLet(pat, scrutinee, block) => {
            p.word("while let ");
            emit_pat(pat, p);
            p.word(" = ");
            emit_expr(scrutinee, p);
            p.word(" ");
            emit_block(block, p);
        }
        ExprKind::Block(block) => emit_block(block, p),
        ExprKind::Unsafe(block) => {
            p.word("unsafe ");
            emit_block(block, p);
        }
        ExprKind::ConstBlock(block) => {
            p.word("const ");
            emit_block(block, p);
        }
        ExprKind::AsyncBlock(is_move, block) => {
            p.word(if *is_move { "async move " } else { "async " });
            emit_block(block, p);
        }
        ExprKind::Await(inner) => {
            emit_callee(inner, p);
            p.word(".await");
        }
        ExprKind::Loop(block) => {
            p.word("loop ");
            emit_block(block, p);
        }
        ExprKind::While(cond, block) => {
            p.word("while ");
            emit_expr(cond, p);
            p.word(" ");
            emit_block(block, p);
        }
        ExprKind::ForLoop(pat, iter, block) => {
            p.word("for ");
            emit_pat(pat, p);
            p.word(" in ");
            emit_expr(iter, p);
            p.word(" ");
            emit_block(block, p);
        }
        ExprKind::Match(scrutinee, arms) => emit_match(scrutinee, arms, p),
        ExprKind::Return(value) => emit_keyword_value("return", value.as_deref(), p),
        ExprKind::Break(label, value) => {
            p.word("break");
            if let Some(label) = label {
                p.word(" ");
                emit_lifetime(label, p);
            }
            if let Some(value) = value {
                p.word(" ");
                emit_expr(value, p);
            }
        }
        ExprKind::Continue(label) => {
            p.word("continue");
            if let Some(label) = label {
                p.word(" ");
                emit_lifetime(label, p);
            }
        }
        ExprKind::Labeled(label, inner) => {
            emit_lifetime(label, p);
            p.word(": ");
            emit_expr(inner, p);
        }
        ExprKind::Assign(place, value) => {
            emit_expr(place, p);
            p.word(" = ");
            emit_expr(value, p);
        }
        ExprKind::AssignOp(op, place, value) => {
            emit_expr(place, p);
            p.word(" ");
            p.word(op.node.as_str());
            p.word("= ");
            emit_expr(value, p);
        }
        ExprKind::Cast(inner, ty) => {
            // The operand needs parens only if it binds looser than the cast.
            if expr_precedence(inner) < PREC_CAST {
                p.word("(");
                emit_expr(inner, p);
                p.word(")");
            } else {
                emit_expr(inner, p);
            }
            p.word(" as ");
            emit_type(ty, p);
        }
        ExprKind::Range(start, end, limits) => {
            if let Some(start) = start {
                emit_operand(start, expr_precedence(expr), false, p);
            }
            p.word(match limits {
                RangeLimits::HalfOpen => "..",
                RangeLimits::Closed => "..=",
            });
            if let Some(end) = end {
                emit_operand(end, expr_precedence(expr), false, p);
            }
        }
        ExprKind::Tuple(elems) => {
            p.word("(");
            for (i, elem) in elems.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_expr(elem, p);
            }
            if elems.len() == 1 {
                p.word(",");
            }
            p.word(")");
        }
        ExprKind::Array(elems) => {
            p.word("[");
            for (i, elem) in elems.iter().enumerate() {
                if i > 0 {
                    p.word(", ");
                }
                emit_expr(elem, p);
            }
            p.word("]");
        }
        ExprKind::Repeat(elem, count) => {
            p.word("[");
            emit_expr(elem, p);
            p.word("; ");
            emit_expr(count, p);
            p.word("]");
        }
        ExprKind::Try(inner) => {
            emit_callee(inner, p);
            p.word("?");
        }
        ExprKind::Closure(closure) => emit_closure(closure, p),
        ExprKind::Struct(path, fields, base) => emit_struct_expr(path, fields, base.as_deref(), p),
        ExprKind::MacCall(mac) => emit_mac_call(mac, p),
        ExprKind::Paren(inner) => {
            p.word("(");
            emit_expr(inner, p);
            p.word(")");
        }
        ExprKind::Err => p.word("/* error */"),
    }
}

fn emit_mac_call(mac: &MacCall, p: &mut Printer) {
    emit_path(&mac.path, p);
    p.word("!");
    let (open, close) = mac_delims(mac.delim);
    p.word(open);
    p.word(mac.tokens.as_str());
    p.word(close);
}

fn emit_struct_expr(path: &Path, fields: &[FieldExpr], base: Option<&Expr>, p: &mut Printer) {
    emit_path(path, p);
    if fields.is_empty() && base.is_none() {
        p.word(" {}");
        return;
    }
    p.word(" { ");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            p.word(", ");
        }
        emit_inline_attrs(&field.attrs, p);
        if field.shorthand {
            emit_ident(&field.ident, p);
        } else {
            emit_ident(&field.ident, p);
            p.word(": ");
            emit_expr(&field.expr, p);
        }
    }
    if let Some(base) = base {
        if !fields.is_empty() {
            p.word(", ");
        }
        p.word("..");
        emit_expr(base, p);
    }
    p.word(" }");
}

fn emit_closure(closure: &Closure, p: &mut Printer) {
    if closure.is_move {
        p.word("move ");
    }
    p.word("|");
    for (i, param) in closure.inputs.iter().enumerate() {
        if i > 0 {
            p.word(", ");
        }
        emit_closure_param(param, p);
    }
    p.word("|");
    if let Some(output) = &closure.output {
        p.word(" -> ");
        emit_type(output, p);
    }
    p.word(" ");
    emit_expr(&closure.body, p);
}

fn emit_closure_param(param: &ClosureParam, p: &mut Printer) {
    emit_pat(&param.pat, p);
    if let Some(ty) = &param.ty {
        p.word(": ");
        emit_type(ty, p);
    }
}

/// Emits an `open … close` comma-separated list that stays on one line when it fits within
/// `max_width`, and otherwise breaks one element per line with the closing delimiter
/// out-dented. The consistent box makes it all-or-nothing, like rustfmt.
fn emit_comma_list<T>(open: &str, items: &[T], close: &str, p: &mut Printer, mut emit: impl FnMut(&T, &mut Printer)) {
    p.word(open);
    p.cbox();
    p.zerobreak();
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            p.word(",");
            p.space();
        }
        emit(item, p);
    }
    p.dedent_break();
    p.end();
    p.word(close);
}

fn emit_args(args: &[Expr], p: &mut Printer) {
    emit_comma_list("(", args, ")", p, emit_expr);
}

fn emit_if(cond: &Expr, then: &Block, els: Option<&Expr>, p: &mut Printer) {
    p.word("if ");
    emit_expr(cond, p);
    p.word(" ");
    emit_block(then, p);
    if let Some(else_expr) = els {
        p.word(" else ");
        emit_expr(else_expr, p);
    }
}

fn emit_keyword_value(keyword: &str, value: Option<&Expr>, p: &mut Printer) {
    p.word(keyword);
    if let Some(expr) = value {
        p.word(" ");
        emit_expr(expr, p);
    }
}

fn emit_unary(op: &UnOp, operand: &Expr, p: &mut Printer) {
    p.word(op.node.as_str());
    if expr_precedence(operand) < PREC_PREFIX {
        p.word("(");
        emit_expr(operand, p);
        p.word(")");
    } else {
        emit_expr(operand, p);
    }
}

/// Emits a binary operand, parenthesising only when precedence requires it. For a
/// left-associative operator the left child needs parens when it binds *looser* than the
/// parent; the right child also needs them at *equal* precedence.
fn emit_operand(child: &Expr, parent_prec: u8, is_right: bool, p: &mut Printer) {
    let child_prec = expr_precedence(child);
    let needs_parens = if is_right { child_prec <= parent_prec } else { child_prec < parent_prec };
    if needs_parens {
        p.word("(");
        emit_expr(child, p);
        p.word(")");
    } else {
        emit_expr(child, p);
    }
}

fn emit_callee(callee: &Expr, p: &mut Printer) {
    // A call binds tighter than any operator, so a non-atomic callee needs parens.
    if expr_precedence(callee) < PREC_UNAMBIGUOUS {
        p.word("(");
        emit_expr(callee, p);
        p.word(")");
    } else {
        emit_expr(callee, p);
    }
}

fn emit_lit(lit: &Lit, p: &mut Printer) {
    let symbol = lit.symbol.as_str();
    match lit.kind {
        LitKind::Int | LitKind::Float | LitKind::Bool | LitKind::Err => p.word(symbol),
        LitKind::Str => {
            p.word("\"");
            p.word(symbol);
            p.word("\"");
        }
        LitKind::Char => {
            p.word("'");
            p.word(symbol);
            p.word("'");
        }
        LitKind::Byte => {
            p.word("b'");
            p.word(symbol);
            p.word("'");
        }
        LitKind::ByteStr => {
            p.word("b\"");
            p.word(symbol);
            p.word("\"");
        }
        LitKind::CStr => {
            p.word("c\"");
            p.word(symbol);
            p.word("\"");
        }
    }
    if let Some(suffix) = lit.suffix {
        p.word(suffix.as_str());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrugo_common::{Atom, DUMMY_SP, Span};

    fn cfg() -> Config {
        Config::default()
    }

    fn int(n: &str) -> Expr {
        Expr::new(
            ExprKind::Lit(Lit { span: DUMMY_SP, kind: LitKind::Int, symbol: Atom::new(n), suffix: None }),
            DUMMY_SP,
        )
    }

    #[cfg(feature = "sourcemap")]
    #[test]
    fn source_map_records_in_bounds_offsets() {
        use ferrugo_common::BytePos;
        // Two nested expressions with distinct spans; their mapped offsets must point inside
        // the emitted string and follow emit order.
        let inner =
            Expr::new(ExprKind::Lit(Lit { span: Span::new(BytePos(10), BytePos(11)), kind: LitKind::Int, symbol: Atom::new("1"), suffix: None }), Span::new(BytePos(10), BytePos(11)));
        let outer = Expr::new(
            ExprKind::Unary(UnOp { node: ferrugo_ast::UnOpKind::Neg, span: DUMMY_SP }, Box::new(inner)),
            Span::new(BytePos(9), BytePos(11)),
        );
        let (code, map) = to_string_mapped(&outer, &cfg());
        assert_eq!(code, "-1");
        assert!(map.mappings.len() >= 2, "expected mappings for both exprs: {:?}", map.mappings);
        for m in &map.mappings {
            assert!((m.out as usize) <= code.len(), "offset {} out of bounds for {code:?}", m.out);
        }
        // The outer expr is emitted before the inner operand.
        assert!(map.mappings[0].out <= map.mappings[1].out, "mappings out of emit order: {:?}", map.mappings);
    }

    fn bin(op: ferrugo_ast::BinOpKind, l: Expr, r: Expr) -> Expr {
        Expr::new(
            ExprKind::Binary(ferrugo_ast::BinOp { node: op, span: DUMMY_SP }, Box::new(l), Box::new(r)),
            DUMMY_SP,
        )
    }

    #[test]
    fn minimal_parens_for_precedence() {
        use ferrugo_ast::BinOpKind::{Add, Mul};
        // 1 + 2 * 3 needs no parens.
        let e = bin(Add, int("1"), bin(Mul, int("2"), int("3")));
        assert_eq!(to_string(&e, &cfg()), "1 + 2 * 3");
        // (1 + 2) * 3 does need them.
        let e = bin(Mul, bin(Add, int("1"), int("2")), int("3"));
        assert_eq!(to_string(&e, &cfg()), "(1 + 2) * 3");
    }

    #[test]
    fn right_associative_grouping_is_parenthesised() {
        use ferrugo_ast::BinOpKind::Sub;
        // 1 - (2 - 3): the right subtraction needs parens under left-associative `-`.
        let e = bin(Sub, int("1"), bin(Sub, int("2"), int("3")));
        assert_eq!(to_string(&e, &cfg()), "1 - (2 - 3)");
        // (1 - 2) - 3 prints without parens.
        let e = bin(Sub, bin(Sub, int("1"), int("2")), int("3"));
        assert_eq!(to_string(&e, &cfg()), "1 - 2 - 3");
    }

    #[test]
    fn emits_a_function() {
        // codegen does not depend on the parser, so the AST is hand-built here.
        let out = emit_file(&hand_built_add(), &cfg()).code;
        assert!(out.contains("fn add(a: i32, b: i32) -> i32 {"), "{out}");
        assert!(out.contains("a + b"), "{out}");
    }

    fn hand_built_add() -> Crate {
        use ferrugo_ast::{BinOpKind, Fn};
        let mk_ident = |s: &str| Ident::from_str(s, DUMMY_SP);
        let i32_ty = Type { span: DUMMY_SP, kind: TypeKind::Path(Path::from_ident(mk_ident("i32"))) };
        let param = |name: &str| Param {
            span: DUMMY_SP,
            pat: Pat {
                span: DUMMY_SP,
                kind: PatKind::Ident(ferrugo_ast::BindingMode::default(), mk_ident(name), None),
            },
            ty: i32_ty.clone(),
        };
        let body_expr = bin(
            BinOpKind::Add,
            Expr::new(ExprKind::Path(Path::from_ident(mk_ident("a"))), DUMMY_SP),
            Expr::new(ExprKind::Path(Path::from_ident(mk_ident("b"))), DUMMY_SP),
        );
        let block = Block {
            span: DUMMY_SP,
            stmts: smallvec::smallvec![Stmt { span: DUMMY_SP, attrs: Vec::new(), kind: StmtKind::Expr(Box::new(body_expr)) }],
        };
        let f = Fn {
            is_const: false,
            is_async: false,
            is_unsafe: false,
            abi: None,
            ident: mk_ident("add"),
            generics: ferrugo_ast::Generics::default(),
            receiver: None,
            inputs: smallvec::smallvec![param("a"), param("b")],
            output: Some(i32_ty),
            body: Some(block),
        };
        Crate {
            span: Span::new(ferrugo_common::BytePos(0), ferrugo_common::BytePos(0)),
            attrs: Vec::new(),
            items: vec![Item {
                span: DUMMY_SP,
                attrs: Vec::new(),
                vis: Visibility::default(),
                kind: ItemKind::Fn(Box::new(f)),
            }],
        }
    }
}

/// Width-aware wrapping of signature lists (parameters, generic parameters, where-clauses).
/// These exercise the round-trip property end-to-end via the parser (a dev-dependency): a
/// signature wider than `max_width` must wrap, every wrapped line must stay within the margin,
/// and re-parsing the wrapped output must yield the original AST. Short signatures must not wrap.
#[cfg(test)]
mod wrapping_tests {
    use super::*;
    use ferrugo_common::Edition;
    use ferrugo_parser::parse_item;

    fn parse(src: &str) -> Item {
        let parsed = parse_item(src, Edition::Edition2024);
        assert!(!parsed.has_errors(), "parse {src:?}: {:?}", parsed.diagnostics);
        parsed.node
    }

    /// Renders `src`, asserts every line is within the margin, and asserts the output re-parses
    /// to the same AST. Returns the rendered string for further per-case assertions.
    fn render_checked(src: &str) -> String {
        let item = parse(src);
        let out = to_string(&item, &Config::default());
        for line in out.lines() {
            assert!(line.chars().count() <= Config::default().max_width, "line over margin:\n{out}");
        }
        let reparsed = parse_item(&out, Edition::Edition2024);
        assert!(!reparsed.has_errors(), "wrapped output did not re-parse:\n{out}");
        assert_eq!(item, reparsed.node, "wrapping changed the AST:\nIN:  {src}\nOUT:\n{out}");
        out
    }

    #[test]
    fn short_signatures_do_not_wrap() {
        // Each of these fits within 100 columns and must stay on one line, byte for byte.
        assert_eq!(to_string(&parse("fn add(a: i32, b: i32) -> i32 { a + b }"), &Config::default()),
            "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}");
        assert_eq!(to_string(&parse("fn empty() {}"), &Config::default()), "fn empty() {}");
        assert_eq!(to_string(&parse("fn decl();"), &Config::default()), "fn decl();");
        assert_eq!(to_string(&parse("fn g<T>(x: T) -> T { x }"), &Config::default()),
            "fn g<T>(x: T) -> T {\n    x\n}");
        // A short where-clause stays inline on the signature line.
        assert_eq!(to_string(&parse("fn w<T>(x: T) where T: Clone { x }"), &Config::default()),
            "fn w<T>(x: T) where T: Clone {\n    x\n}");
    }

    #[test]
    fn wide_parameter_list_wraps_one_per_line() {
        let out = render_checked(
            "fn really_long_function_name(alpha_param: TypeAlpha, beta_param: TypeBeta, \
             gamma_param: TypeGamma, delta_param: TypeDelta) -> ReturnType { body() }",
        );
        assert!(out.contains("really_long_function_name(\n"), "params did not wrap:\n{out}");
        // One parameter per line, indented one level, closing paren out-dented to the base.
        assert!(out.contains("\n    alpha_param: TypeAlpha,\n"), "param indent wrong:\n{out}");
        assert!(out.contains("\n) -> ReturnType {"), "closing paren not out-dented:\n{out}");
    }

    #[test]
    fn wide_generic_parameter_list_wraps() {
        let out = render_checked(
            "fn convert<FromTypeParameter, IntoTypeParameter, ErrorTypeParameter, ExtraTypeParameter>\
             (input: FromTypeParameter) -> IntoTypeParameter { go() }",
        );
        assert!(out.contains("convert<\n"), "generics did not wrap:\n{out}");
        assert!(out.contains("\n    FromTypeParameter,\n"), "generic indent wrong:\n{out}");
    }

    #[test]
    fn wide_where_clause_breaks_where_and_predicates() {
        let out = render_checked(
            "fn f(x: i32) where Taaaaaaaaaaaaaaaaaaaaaaaaaa: BoundOne, \
             Ubbbbbbbbbbbbbbbbbbbbbbbbbbb: BoundTwo, Vcccccccccccccccccc: BoundThree { x() }",
        );
        // `where` on its own line at the base column; predicates indented one level; `{` at base.
        assert!(out.contains("\nwhere\n"), "where did not break onto its own line:\n{out}");
        assert!(out.contains("\n    Taaaaaaaaaaaaaaaaaaaaaaaaaa: BoundOne,\n"), "predicate indent wrong:\n{out}");
        assert!(out.contains("\n{\n"), "opening brace not at base column:\n{out}");
    }

    #[test]
    fn wide_method_with_self_receiver_wraps() {
        let out = render_checked(
            "impl Service { fn handle(&self, request_argument: RequestType, response_argument: \
             ResponseType, context_argument: ContextType) -> Outcome { run() } }",
        );
        // The receiver is the first wrapped element.
        assert!(out.contains("fn handle(\n"), "method params did not wrap:\n{out}");
        assert!(out.contains("&self,\n"), "self receiver not first wrapped element:\n{out}");
    }

    #[test]
    fn wide_impl_and_trait_headers_keep_body_indented() {
        // A wide trait header wraps its generics while its items stay correctly indented.
        let out = render_checked(
            "trait Repository<EntityTypeParameter, IdentifierTypeParameter, ErrorTypeParameter, \
             QueryTypeParameter, FilterTypeParameter> { fn find(id: IdentifierTypeParameter); }",
        );
        assert!(out.contains("Repository<\n"), "trait generics did not wrap:\n{out}");
        assert!(out.contains("\n    fn find("), "trait item not indented one level:\n{out}");
    }

    #[test]
    fn braceless_declaration_wraps_and_indents_params() {
        let out = render_checked(
            "fn declaration_with_many_parameters(alpha: TypeA, beta: TypeB, gamma: TypeC, \
             delta: TypeD, epsilon: TypeE);",
        );
        assert!(out.contains("declaration_with_many_parameters(\n"), "decl params did not wrap:\n{out}");
        assert!(out.contains("\n    alpha: TypeA,\n"), "decl param indent wrong:\n{out}");
        assert!(out.trim_end().ends_with(");"), "braceless decl must end with `);`:\n{out}");
    }
}
