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
//! Holes are expression-position only in this version: `#x` captures must be `Into<Expr>`.

use proc_macro2::{Group, Ident, TokenStream, TokenTree};
use quote::quote;

use ferrugo_ast::{Expr, ExprKind};
use ferrugo_common::Edition;
use ferrugo_visit::{VisitMut, VisitMutWith};

/// The prefix of a generated sentinel identifier standing in for a `#hole`.
const HOLE_PREFIX: &str = "__ferrugo_quote_hole_";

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
}

/// One captured `#hole`: its sentinel name and the tokens of the interpolated expression.
struct Hole {
    sentinel: String,
    capture: TokenStream,
}

/// Expands a `quote_*!` invocation into code that builds the AST node.
#[must_use]
pub fn expand(kind: EntryKind, input: TokenStream) -> TokenStream {
    let mut holes = Vec::new();
    let rewritten = rewrite_holes(input, &mut holes);
    let src = rewritten.to_string();

    if let Err(message) = kind.validate(&src) {
        let msg = format!("quote! could not parse {} from `{}`: {message}", kind.what(), src.trim());
        return quote! { ::core::compile_error!(#msg) };
    }

    let parse = kind.runtime_parse();
    let pushes = holes.iter().map(|h| {
        let name = &h.sentinel;
        let capture = &h.capture;
        quote! { __subst.push_expr(#name, ::core::convert::Into::into(#capture)); }
    });

    quote! {{
        let mut __node = #parse(#src);
        let mut __subst = ::ferrugo_quote_engine::Substituter::new();
        #(#pushes)*
        ::ferrugo_quote_engine::__apply(&mut __node, &mut __subst);
        __node
    }}
}

/// Walks `ts`, replacing each `#ident` with a fresh sentinel identifier and recording the
/// captured identifier. Recurses into delimited groups so holes nested in `( )`/`[ ]`/`{ }`
/// are found.
fn rewrite_holes(ts: TokenStream, holes: &mut Vec<Hole>) -> TokenStream {
    let mut out = Vec::new();
    let mut iter = ts.into_iter().peekable();
    while let Some(tt) = iter.next() {
        match tt {
            TokenTree::Punct(p) if p.as_char() == '#' => {
                if let Some(TokenTree::Ident(id)) = iter.peek() {
                    let capture: TokenStream = TokenTree::Ident(id.clone()).into();
                    let span = id.span();
                    iter.next(); // consume the captured identifier
                    let sentinel = format!("{HOLE_PREFIX}{}", holes.len());
                    out.push(TokenTree::Ident(Ident::new(&sentinel, span)));
                    holes.push(Hole { sentinel, capture });
                } else {
                    out.push(TokenTree::Punct(p));
                }
            }
            TokenTree::Group(g) => {
                let inner = rewrite_holes(g.stream(), holes);
                let mut replaced = Group::new(g.delimiter(), inner);
                replaced.set_span(g.span());
                out.push(TokenTree::Group(replaced));
            }
            other => out.push(other),
        }
    }
    out.into_iter().collect()
}

// ---- runtime support (compiled into the generated code; no syn, no proc-macro2) -------------

/// If `expr` is a single-segment path naming a quote sentinel, returns that name.
fn hole_name(expr: &Expr) -> Option<&str> {
    let ExprKind::Path(path) = &expr.kind else { return None };
    let ident = path.as_ident()?;
    let name = ident.name.as_str();
    name.starts_with(HOLE_PREFIX).then_some(name)
}

/// A [`VisitMut`] pass that replaces each sentinel expression with its captured value.
#[derive(Default)]
pub struct Substituter {
    captures: Vec<(String, Option<Expr>)>,
}

impl Substituter {
    #[must_use]
    pub fn new() -> Substituter {
        Substituter { captures: Vec::new() }
    }

    /// Registers the captured expression for a sentinel.
    pub fn push_expr(&mut self, sentinel: &str, expr: Expr) {
        self.captures.push((sentinel.to_owned(), Some(expr)));
    }

    fn take(&mut self, name: &str) -> Option<Expr> {
        self.captures.iter_mut().find(|(s, _)| s == name).and_then(|(_, slot)| slot.take())
    }
}

impl VisitMut for Substituter {
    fn visit_mut_expr(&mut self, expr: &mut Expr) {
        // Resolve the hole name to an owned string first, releasing the borrow of `expr` so it
        // can be reassigned below.
        if let Some(name) = hole_name(expr).map(str::to_owned) {
            if let Some(capture) = self.take(&name) {
                *expr = capture; // do not recurse into the user-provided capture
                return;
            }
        }
        expr.visit_mut_children_with(self);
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
        let mut holes = Vec::new();
        let out = rewrite_holes(input, &mut holes);
        assert_eq!(holes.len(), 1);
        assert_eq!(holes[0].sentinel, "__ferrugo_quote_hole_0");
        assert!(out.to_string().contains("__ferrugo_quote_hole_0"));
    }

    #[test]
    fn rewrite_finds_holes_inside_groups() {
        let input: TokenStream = "f(#a, [#b])".parse().unwrap();
        let mut holes = Vec::new();
        let _ = rewrite_holes(input, &mut holes);
        assert_eq!(holes.len(), 2);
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
    fn expand_reports_parse_errors_as_compile_error() {
        let out = expand(EntryKind::Expr, "1 +".parse().unwrap()).to_string();
        assert!(out.contains("compile_error"), "{out}");
    }
}
