//! The expansion engine behind ferrugo's `quote!` family.
//!
//! `quote_expr!(1 + #x)` builds a [`ferrugo_ast::Expr`] with the value of `x` spliced in. Rather
//! than hand-lower every node kind, the engine **dogfoods the parser**: at macro-expansion time
//! it replaces each `#hole` with a sentinel identifier, stringifies the template, and validates
//! it through [`ferrugo_parser`]. The generated code re-parses that string at run time and runs a
//! [`Substituter`] [`VisitMut`](ferrugo_visit::VisitMut) pass that swaps each sentinel node for
//! the captured value. The parser is therefore the single source of truth for the grammar, every
//! node kind is supported for free, and **`syn` appears nowhere on the runtime path**.
//!
//! A `#hole`'s capture is interpreted according to the macro's [`EntryKind`]: expression
//! macros capture `Into<Expr>`, [`Type`](EntryKind::Type) holes capture `Into<Type>`, and
//! [`Pat`](EntryKind::Pat) holes capture `Into<Pat>`. Repetition `#(inner)sep*` is also
//! supported in expression-`Vec` positions (call/method args, arrays, tuples): it splices a
//! whole iterable of expressions in place of one element.

use proc_macro2::{Delimiter, Group, Ident, TokenStream, TokenTree};
use quote::quote;

use ferrugo_ast::{Expr, ExprKind, Pat, PatKind, Type, TypeKind};
use ferrugo_common::Edition;
use ferrugo_visit::{VisitMut, VisitMutWith};

/// The prefix of a generated sentinel identifier standing in for a `#hole`.
const HOLE_PREFIX: &str = "__ferrugo_quote_hole_";

/// The prefix of a generated sentinel identifier standing in for a `#(..)sep*` repetition.
const REP_PREFIX: &str = "__ferrugo_quote_rep_";

/// Which parser entry a `quote_*!` macro targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    Expr,
    Stmt,
    Item,
    Block,
    Type,
    Pat,
}

impl EntryKind {
    fn what(self) -> &'static str {
        match self {
            EntryKind::Expr => "an expression",
            EntryKind::Stmt => "a statement",
            EntryKind::Item => "an item",
            EntryKind::Block => "a block",
            EntryKind::Type => "a type",
            EntryKind::Pat => "a pattern",
        }
    }

    /// Parses `src` with the matching entry, reporting whether it parsed cleanly.
    fn validate(self, src: &str) -> Result<(), String> {
        let ed = Edition::default();
        let diagnostics = match self {
            EntryKind::Expr => ferrugo_parser::parse_expr(src, ed).diagnostics,
            EntryKind::Stmt => ferrugo_parser::parse_stmt(src, ed).diagnostics,
            EntryKind::Item => ferrugo_parser::parse_item(src, ed).diagnostics,
            EntryKind::Block => ferrugo_parser::parse_block(src, ed).diagnostics,
            EntryKind::Type => ferrugo_parser::parse_type(src, ed).diagnostics,
            EntryKind::Pat => ferrugo_parser::parse_pat(src, ed).diagnostics,
        };
        match diagnostics.first() {
            Some(d) => Err(d.message.clone()),
            None => Ok(()),
        }
    }

    /// The fully-qualified runtime parser helper this entry expands to.
    fn runtime_parse(self) -> TokenStream {
        match self {
            EntryKind::Expr => quote! { ::ferrugo_quote_engine::__parse_expr },
            EntryKind::Stmt => quote! { ::ferrugo_quote_engine::__parse_stmt },
            EntryKind::Item => quote! { ::ferrugo_quote_engine::__parse_item },
            EntryKind::Block => quote! { ::ferrugo_quote_engine::__parse_block },
            EntryKind::Type => quote! { ::ferrugo_quote_engine::__parse_type },
            EntryKind::Pat => quote! { ::ferrugo_quote_engine::__parse_pat },
        }
    }

    /// The position a `#hole` occupies for this entry, which dictates the [`Substituter`] map a
    /// captured value is registered in and the `Into` target it is coerced through.
    fn hole_kind(self) -> HoleKind {
        match self {
            EntryKind::Type => HoleKind::Type,
            EntryKind::Pat => HoleKind::Pat,
            EntryKind::Expr | EntryKind::Stmt | EntryKind::Item | EntryKind::Block => HoleKind::Expr,
        }
    }
}

/// The grammar position a `#hole` substitutes into, fixed by the macro's [`EntryKind`].
#[derive(Clone, Copy)]
enum HoleKind {
    Expr,
    Type,
    Pat,
}

impl HoleKind {
    /// The `Substituter` method and `Into` target this hole expands to: `__subst.<push>(name,
    /// Into::<<target>>::into(capture))`.
    fn push_and_target(self) -> (TokenStream, TokenStream) {
        match self {
            HoleKind::Expr => (quote!(push_expr), quote!(::ferrugo_ast::Expr)),
            HoleKind::Type => (quote!(push_type), quote!(::ferrugo_ast::Type)),
            HoleKind::Pat => (quote!(push_pat), quote!(::ferrugo_ast::Pat)),
        }
    }
}

/// One captured `#hole`: its sentinel name and the tokens of the interpolated expression.
struct Hole {
    sentinel: String,
    capture: TokenStream,
}

/// One captured `#(inner)sep*` repetition.
struct Rep {
    /// The rep-sentinel ident standing in for the whole `#(..)sep*` in the outer template.
    sentinel: String,
    /// The stringified inner template, with its single `#var` replaced by `inner_hole`.
    inner_template: String,
    /// The hole sentinel that `#var` became inside `inner_template`.
    inner_hole: String,
    /// The tokens of the iterable (`var`), iterated once per output element.
    iterable: TokenStream,
}

/// The holes and repetitions discovered while rewriting a `quote!` template.
#[derive(Default)]
struct Rewrite {
    holes: Vec<Hole>,
    reps: Vec<Rep>,
}

/// Expands a `quote_*!` invocation into code that builds the AST node.
#[must_use]
pub fn expand(kind: EntryKind, input: TokenStream) -> TokenStream {
    let mut rw = Rewrite::default();
    let rewritten = rewrite_holes(input, &mut rw);
    let src = rewritten.to_string();

    if let Err(message) = kind.validate(&src) {
        let msg = format!("quote! could not parse {} from `{}`: {message}", kind.what(), src.trim());
        return quote! { ::core::compile_error!(#msg) };
    }

    let parse = kind.runtime_parse();
    let (push, target) = kind.hole_kind().push_and_target();
    let pushes = rw.holes.iter().map(|h| {
        let name = &h.sentinel;
        let capture = &h.capture;
        quote! { __subst.#push(#name, ::core::convert::Into::<#target>::into(#capture)); }
    });
    // Repetitions always produce `Vec<Expr>`: they are only valid in expression-`Vec` positions.
    let rep_blocks = rw.reps.iter().map(|r| {
        let name = &r.sentinel;
        let inner = &r.inner_template;
        let inner_hole = &r.inner_hole;
        let iterable = &r.iterable;
        quote! {
            let mut __rep: ::std::vec::Vec<::ferrugo_ast::Expr> = ::std::vec::Vec::new();
            for __e in #iterable {
                let mut __inner = ::ferrugo_quote_engine::__parse_expr(#inner);
                let mut __is = ::ferrugo_quote_engine::Substituter::new();
                __is.push_expr(#inner_hole, ::core::convert::Into::<::ferrugo_ast::Expr>::into(__e));
                ::ferrugo_quote_engine::__apply(&mut __inner, &mut __is);
                __rep.push(__inner);
            }
            __subst.push_rep(#name, __rep);
        }
    });

    quote! {{
        let mut __node = #parse(#src);
        let mut __subst = ::ferrugo_quote_engine::Substituter::new();
        #(#pushes)*
        #({ #rep_blocks })*
        ::ferrugo_quote_engine::__apply(&mut __node, &mut __subst);
        __node
    }}
}

/// Walks `ts`, replacing each `#ident` with a fresh sentinel identifier (recorded as a [`Hole`])
/// and each `#(inner)sep*` with a fresh rep-sentinel (recorded as a [`Rep`]). Recurses into
/// delimited groups so holes nested in `( )`/`[ ]`/`{ }` are found.
fn rewrite_holes(ts: TokenStream, rw: &mut Rewrite) -> TokenStream {
    let mut out = Vec::new();
    let mut iter = ts.into_iter().peekable();
    while let Some(tt) = iter.next() {
        match tt {
            TokenTree::Punct(p) if p.as_char() == '#' => {
                match iter.peek() {
                    Some(TokenTree::Ident(id)) => {
                        let capture: TokenStream = TokenTree::Ident(id.clone()).into();
                        let span = id.span();
                        iter.next(); // consume the captured identifier
                        let sentinel = format!("{HOLE_PREFIX}{}", rw.holes.len());
                        out.push(TokenTree::Ident(Ident::new(&sentinel, span)));
                        rw.holes.push(Hole { sentinel, capture });
                    }
                    // `#(inner)sep*` — a repetition. The group's stream is the inner template.
                    Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
                        let TokenTree::Group(g) = iter.next().unwrap() else { unreachable!() };
                        let span = g.span();
                        consume_separator_and_star(&mut iter);
                        let sentinel = rewrite_repetition(g.stream(), rw);
                        out.push(TokenTree::Ident(Ident::new(&sentinel, span)));
                    }
                    _ => out.push(TokenTree::Punct(p)),
                }
            }
            TokenTree::Group(g) => {
                let inner = rewrite_holes(g.stream(), rw);
                let mut replaced = Group::new(g.delimiter(), inner);
                replaced.set_span(g.span());
                out.push(TokenTree::Group(replaced));
            }
            other => out.push(other),
        }
    }
    out.into_iter().collect()
}

/// Consumes the optional separator punct and the trailing `*` of a `#(..)sep*` repetition.
/// The separator is dropped: the containing node (array/call) supplies its own commas.
fn consume_separator_and_star(iter: &mut std::iter::Peekable<proc_macro2::token_stream::IntoIter>) {
    // An optional single separator punct (anything that is not the closing `*`).
    if let Some(TokenTree::Punct(p)) = iter.peek() {
        if p.as_char() != '*' {
            iter.next();
        }
    }
    // The `*`. A malformed template (missing `*`) is caught later when the rep-sentinel
    // fails to parse in expression position, surfacing a `compile_error!`.
    if let Some(TokenTree::Punct(p)) = iter.peek() {
        if p.as_char() == '*' {
            iter.next();
        }
    }
}

/// Records a repetition: rewrites the inner template (whose single `#var` must already be the
/// only hole) and returns a fresh rep-sentinel name to splice into the outer template.
fn rewrite_repetition(inner: TokenStream, rw: &mut Rewrite) -> String {
    let mut inner_rw = Rewrite::default();
    let rewritten = rewrite_holes(inner, &mut inner_rw);

    // The inner template must contain exactly one `#var` (the iterable) and no nested reps.
    if inner_rw.holes.len() != 1 || !inner_rw.reps.is_empty() {
        // Leave a marker the outer parse will reject, yielding a clear `compile_error!`.
        return format!("{REP_PREFIX}bad_{}", rw.reps.len());
    }
    let hole = inner_rw.holes.pop().unwrap();
    let sentinel = format!("{REP_PREFIX}{}", rw.reps.len());
    rw.reps.push(Rep {
        sentinel: sentinel.clone(),
        inner_template: rewritten.to_string(),
        inner_hole: hole.sentinel,
        iterable: hole.capture,
    });
    sentinel
}

// ---- runtime support (compiled into the generated code; no syn, no proc-macro2) -------------

/// If `expr` is a single-segment path naming a `#hole` sentinel, returns that name.
fn hole_name(expr: &Expr) -> Option<&str> {
    let ExprKind::Path(path) = &expr.kind else { return None };
    sentinel_of(path.as_ident()?.name.as_str(), HOLE_PREFIX)
}

/// If `ty` is a single-segment path naming a `#hole` sentinel, returns that name.
fn type_hole_name(ty: &Type) -> Option<&str> {
    let TypeKind::Path(path) = &ty.kind else { return None };
    sentinel_of(path.as_ident()?.name.as_str(), HOLE_PREFIX)
}

/// If `pat` is a sentinel binding/path naming a `#hole`, returns that name. A bare `#x` in
/// pattern position parses as an `Ident` binding named the sentinel.
fn pat_hole_name(pat: &Pat) -> Option<&str> {
    let name = match &pat.kind {
        PatKind::Ident(_, ident, None) => ident.name.as_str(),
        PatKind::Path(path) => path.as_ident()?.name.as_str(),
        _ => return None,
    };
    sentinel_of(name, HOLE_PREFIX)
}

/// If `expr` is a single-segment path naming a repetition sentinel, returns that name.
fn rep_name(expr: &Expr) -> Option<&str> {
    let ExprKind::Path(path) = &expr.kind else { return None };
    sentinel_of(path.as_ident()?.name.as_str(), REP_PREFIX)
}

/// Returns `name` if it is a sentinel with the given prefix.
fn sentinel_of<'a>(name: &'a str, prefix: &str) -> Option<&'a str> {
    name.starts_with(prefix).then_some(name)
}

/// Splices any repetition sentinels found in `args` (an expression-`Vec` position) for their
/// registered `Vec<Expr>`, walking back-to-front so splices don't disturb later indices.
fn splice_reps(subst: &mut Substituter, args: &mut Vec<Expr>) {
    let mut i = args.len();
    while i > 0 {
        i -= 1;
        if let Some(name) = rep_name(&args[i]).map(str::to_owned) {
            if let Some(exprs) = subst.take_rep(&name) {
                args.splice(i..=i, exprs);
            }
        }
    }
}

/// A [`VisitMut`] pass that replaces each sentinel node with its captured value. Holes live in
/// one of three maps by grammar position (expression / type / pattern); repetitions splice an
/// expression `Vec` into call/method-call/array/tuple argument lists.
#[derive(Default)]
pub struct Substituter {
    exprs: Vec<(String, Option<Expr>)>,
    types: Vec<(String, Option<Type>)>,
    pats: Vec<(String, Option<Pat>)>,
    reps: Vec<(String, Option<Vec<Expr>>)>,
}

impl Substituter {
    #[must_use]
    pub fn new() -> Substituter {
        Substituter::default()
    }

    /// Registers the captured expression for an expression-position sentinel.
    pub fn push_expr(&mut self, sentinel: &str, expr: Expr) {
        self.exprs.push((sentinel.to_owned(), Some(expr)));
    }

    /// Registers the captured type for a type-position sentinel.
    pub fn push_type(&mut self, sentinel: &str, ty: Type) {
        self.types.push((sentinel.to_owned(), Some(ty)));
    }

    /// Registers the captured pattern for a pattern-position sentinel.
    pub fn push_pat(&mut self, sentinel: &str, pat: Pat) {
        self.pats.push((sentinel.to_owned(), Some(pat)));
    }

    /// Registers the expanded element list for a repetition sentinel.
    pub fn push_rep(&mut self, sentinel: &str, exprs: Vec<Expr>) {
        self.reps.push((sentinel.to_owned(), Some(exprs)));
    }

    fn take_expr(&mut self, name: &str) -> Option<Expr> {
        take_slot(&mut self.exprs, name)
    }

    fn take_type(&mut self, name: &str) -> Option<Type> {
        take_slot(&mut self.types, name)
    }

    fn take_pat(&mut self, name: &str) -> Option<Pat> {
        take_slot(&mut self.pats, name)
    }

    fn take_rep(&mut self, name: &str) -> Option<Vec<Expr>> {
        take_slot(&mut self.reps, name)
    }
}

/// Removes and returns the captured value registered for `name`, if any.
fn take_slot<T>(slots: &mut [(String, Option<T>)], name: &str) -> Option<T> {
    slots.iter_mut().find(|(s, _)| s == name).and_then(|(_, slot)| slot.take())
}

impl VisitMut for Substituter {
    fn visit_mut_expr(&mut self, expr: &mut Expr) {
        // Resolve the hole name to an owned string first, releasing the borrow of `expr` so it
        // can be reassigned below.
        if let Some(name) = hole_name(expr).map(str::to_owned) {
            if let Some(capture) = self.take_expr(&name) {
                *expr = capture; // do not recurse into the user-provided capture
                return;
            }
        }
        // `(#(#xs),*)` parses as a parenthesised single expression rather than a tuple, so a
        // repetition that is the sole content of a paren becomes a tuple of the spliced elements
        // (0 elements -> the unit `()`, 1 -> a 1-tuple, etc.).
        let paren_rep = match &expr.kind {
            ExprKind::Paren(inner) => rep_name(inner).map(str::to_owned),
            _ => None,
        };
        if let Some(name) = paren_rep {
            if let Some(exprs) = self.take_rep(&name) {
                expr.kind = ExprKind::Tuple(exprs); // expansion is final; no recursion
                return;
            }
        }
        // Splice repetitions into argument lists before recursing into the (now wider) children.
        match &mut expr.kind {
            ExprKind::Call(_, args)
            | ExprKind::MethodCall(_, _, args)
            | ExprKind::Array(args)
            | ExprKind::Tuple(args) => splice_reps(self, args),
            _ => {}
        }
        expr.visit_mut_children_with(self);
    }

    fn visit_mut_type(&mut self, ty: &mut Type) {
        if let Some(name) = type_hole_name(ty).map(str::to_owned) {
            if let Some(capture) = self.take_type(&name) {
                *ty = capture;
                return;
            }
        }
        ty.visit_mut_children_with(self);
    }

    fn visit_mut_pat(&mut self, pat: &mut Pat) {
        if let Some(name) = pat_hole_name(pat).map(str::to_owned) {
            if let Some(capture) = self.take_pat(&name) {
                *pat = capture;
                return;
            }
        }
        pat.visit_mut_children_with(self);
    }
}

/// Applies a [`Substituter`] to any node. Used by generated code.
pub fn __apply<T: VisitMutWith<Substituter>>(node: &mut T, subst: &mut Substituter) {
    node.visit_mut_with(subst);
}

macro_rules! runtime_parser {
    ($name:ident, $entry:path, $ty:ty, $what:literal) => {
        /// Runtime parser helper used by generated `quote!` code. The template was validated at
        /// expansion time, so a parse error here is a bug rather than user error.
        #[must_use]
        pub fn $name(src: &str) -> $ty {
            $entry(src, ::ferrugo_common::Edition::default()).node
        }
    };
}

runtime_parser!(__parse_expr, ferrugo_parser::parse_expr, ferrugo_ast::Expr, "expression");
runtime_parser!(__parse_stmt, ferrugo_parser::parse_stmt, ferrugo_ast::Stmt, "statement");
runtime_parser!(__parse_item, ferrugo_parser::parse_item, ferrugo_ast::Item, "item");
runtime_parser!(__parse_block, ferrugo_parser::parse_block, ferrugo_ast::Block, "block");
runtime_parser!(__parse_type, ferrugo_parser::parse_type, ferrugo_ast::Type, "type");
runtime_parser!(__parse_pat, ferrugo_parser::parse_pat, ferrugo_ast::Pat, "pattern");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_replaces_hole_with_sentinel() {
        let input: TokenStream = "1 + #x".parse().unwrap();
        let mut rw = Rewrite::default();
        let out = rewrite_holes(input, &mut rw);
        assert_eq!(rw.holes.len(), 1);
        assert_eq!(rw.holes[0].sentinel, "__ferrugo_quote_hole_0");
        assert!(out.to_string().contains("__ferrugo_quote_hole_0"));
    }

    #[test]
    fn rewrite_finds_holes_inside_groups() {
        let input: TokenStream = "f(#a, [#b])".parse().unwrap();
        let mut rw = Rewrite::default();
        let _ = rewrite_holes(input, &mut rw);
        assert_eq!(rw.holes.len(), 2);
    }

    #[test]
    fn rewrite_records_a_repetition() {
        let input: TokenStream = "[#(#xs),*]".parse().unwrap();
        let mut rw = Rewrite::default();
        let out = rewrite_holes(input, &mut rw);
        // The repetition becomes one rep-sentinel; the only top-level hole is inside the rep.
        assert!(rw.holes.is_empty(), "outer holes: {:?}", rw.holes.len());
        assert_eq!(rw.reps.len(), 1);
        let rep = &rw.reps[0];
        assert_eq!(rep.sentinel, "__ferrugo_quote_rep_0");
        assert_eq!(rep.inner_hole, "__ferrugo_quote_hole_0");
        assert_eq!(rep.iterable.to_string(), "xs");
        assert_eq!(rep.inner_template, "__ferrugo_quote_hole_0");
        // The separator and `*` are consumed; the array holds just the rep-sentinel.
        assert!(out.to_string().contains("__ferrugo_quote_rep_0"));
        assert!(!out.to_string().contains('*'));
    }

    #[test]
    fn substituter_replaces_sentinel_expr() {
        // Build `1 + __hole_0`, then substitute the hole with `2`; expect `1 + 2`.
        let ed = Edition::default();
        let mut node = ferrugo_parser::parse_expr("1 + __ferrugo_quote_hole_0", ed).node;
        let two = ferrugo_parser::parse_expr("2", ed).node;
        let mut subst = Substituter::new();
        subst.push_expr("__ferrugo_quote_hole_0", two);
        node.visit_mut_with(&mut subst);

        let expected = ferrugo_parser::parse_expr("1 + 2", ed).node;
        assert_eq!(node, expected);
    }

    #[test]
    fn substituter_replaces_type_hole() {
        let ed = Edition::default();
        let mut node = ferrugo_parser::parse_type("Vec<__ferrugo_quote_hole_0>", ed).node;
        let elem = ferrugo_parser::parse_type("u8", ed).node;
        let mut subst = Substituter::new();
        subst.push_type("__ferrugo_quote_hole_0", elem);
        node.visit_mut_with(&mut subst);
        assert_eq!(node, ferrugo_parser::parse_type("Vec<u8>", ed).node);
    }

    #[test]
    fn substituter_replaces_pat_hole() {
        let ed = Edition::default();
        let mut node = ferrugo_parser::parse_pat("Some(__ferrugo_quote_hole_0)", ed).node;
        let inner = ferrugo_parser::parse_pat("y", ed).node;
        let mut subst = Substituter::new();
        subst.push_pat("__ferrugo_quote_hole_0", inner);
        node.visit_mut_with(&mut subst);
        assert_eq!(node, ferrugo_parser::parse_pat("Some(y)", ed).node);
    }

    #[test]
    fn substituter_splices_a_repetition() {
        let ed = Edition::default();
        let mut node = ferrugo_parser::parse_expr("[__ferrugo_quote_rep_0]", ed).node;
        let a = ferrugo_parser::parse_expr("a", ed).node;
        let b = ferrugo_parser::parse_expr("b", ed).node;
        let mut subst = Substituter::new();
        subst.push_rep("__ferrugo_quote_rep_0", vec![a, b]);
        node.visit_mut_with(&mut subst);
        assert_eq!(node, ferrugo_parser::parse_expr("[a, b]", ed).node);
    }

    #[test]
    fn expand_reports_parse_errors_as_compile_error() {
        let out = expand(EntryKind::Expr, "1 +".parse().unwrap()).to_string();
        assert!(out.contains("compile_error"), "{out}");
    }
}
