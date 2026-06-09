//! # ferrugo
//!
//! A from-scratch, swc-style toolchain for **parsing, transforming, and generating Rust
//! source code**. Add this one crate and you get the whole pipeline:
//!
//! * [`parse_file`] / [`parse_file_recoverable`] — source → typed [`ast::Crate`]
//! * [`visit`]/[`visit_mut`] and the [`prelude`] traits — walk or rewrite the AST
//! * [`to_string`] — AST → formatted Rust
//!
//! ```
//! use ferrugo::prelude::*;
//!
//! // Parse, rewrite every `old` identifier to `new`, and print it back.
//! struct Rename;
//! impl VisitMut for Rename {
//!     fn visit_mut_ident(&mut self, id: &mut Ident) {
//!         if id.name == "old" { id.name = Atom::new("new"); }
//!     }
//! }
//!
//! let mut krate = ferrugo::parse_file("fn old() {}").unwrap();
//! krate.visit_mut_with(&mut Rename);
//! assert!(ferrugo::to_string(&krate).contains("fn new()"));
//! ```
//!
//! Everything is stable Rust, contains no `unsafe`, and never panics on malformed input —
//! recoverable problems surface as diagnostics through [`parse_file_recoverable`].

pub use ferrugo_ast as ast;
pub use ferrugo_codegen as codegen;
pub use ferrugo_common as common;
pub use ferrugo_lexer as lexer;
pub use ferrugo_parser as parse;
pub use ferrugo_visit as visit;

// The quote! family. `ferrugo_quote_engine` is re-exported (and a direct dependency) so the
// code these macros expand to can resolve its `::ferrugo_quote_engine` runtime paths.
pub use ferrugo_quote::{quote_block, quote_expr, quote_item, quote_pat, quote_stmt, quote_type};
#[doc(hidden)]
pub use ferrugo_quote_engine;

mod error;
pub use error::{Error, Result};
pub use ferrugo_parser::Parsed;

use ferrugo_ast::{Block, Crate, Expr, Item, Pat, Stmt, Type};
use ferrugo_codegen::{Config, Emit};
use ferrugo_common::Edition;
use ferrugo_visit::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};

fn collapse<T>(parsed: Parsed<T>) -> Result<T> {
    if parsed.has_errors() {
        Err(Error::new(parsed.diagnostics))
    } else {
        Ok(parsed.node)
    }
}

/// Parses a whole source file, failing if there is any error diagnostic.
///
/// # Errors
///
/// Returns the collected diagnostics if the source does not parse cleanly. Use
/// [`parse_file_recoverable`] to obtain a best-effort AST alongside the diagnostics.
pub fn parse_file(src: &str) -> Result<Crate> {
    collapse(ferrugo_parser::parse_file(src, Edition::default()))
}

/// Parses a whole source file, always returning a best-effort AST plus any diagnostics.
#[must_use]
pub fn parse_file_recoverable(src: &str) -> Parsed<Crate> {
    ferrugo_parser::parse_file(src, Edition::default())
}

/// Parses a single expression.
///
/// # Errors
///
/// Returns the collected diagnostics if the expression does not parse cleanly.
pub fn parse_expr(src: &str) -> Result<Expr> {
    collapse(ferrugo_parser::parse_expr(src, Edition::default()))
}

/// Parses a single item.
///
/// # Errors
///
/// Returns the collected diagnostics if the item does not parse cleanly.
pub fn parse_item(src: &str) -> Result<Item> {
    collapse(ferrugo_parser::parse_item(src, Edition::default()))
}

/// Parses a single type, e.g. `&'a [u8]` or `dyn Iterator<Item = u32>`.
///
/// # Errors
///
/// Returns the collected diagnostics if the type does not parse cleanly.
pub fn parse_type(src: &str) -> Result<Type> {
    collapse(ferrugo_parser::parse_type(src, Edition::default()))
}

/// Parses a single pattern, e.g. `Some(x)` or `[a, b, ..]`.
///
/// # Errors
///
/// Returns the collected diagnostics if the pattern does not parse cleanly.
pub fn parse_pat(src: &str) -> Result<Pat> {
    collapse(ferrugo_parser::parse_pat(src, Edition::default()))
}

/// Parses a single statement, e.g. `let x = 1;` or `foo();`.
///
/// # Errors
///
/// Returns the collected diagnostics if the statement does not parse cleanly.
pub fn parse_stmt(src: &str) -> Result<Stmt> {
    collapse(ferrugo_parser::parse_stmt(src, Edition::default()))
}

/// Parses a single brace-delimited block, e.g. `{ let x = 1; x }`.
///
/// # Errors
///
/// Returns the collected diagnostics if the block does not parse cleanly.
pub fn parse_block(src: &str) -> Result<Block> {
    collapse(ferrugo_parser::parse_block(src, Edition::default()))
}

/// Pretty-prints any AST node with the default configuration.
#[must_use]
pub fn to_string<T: Emit>(node: &T) -> String {
    ferrugo_codegen::to_string(node, &Config::default())
}

/// Parses `src` and re-emits it with comments preserved — a comment-faithful reformat.
///
/// # Errors
///
/// Returns the collected diagnostics if the source does not parse cleanly.
pub fn reformat(src: &str) -> Result<String> {
    let (parsed, comments) = ferrugo_parser::parse_file_with_comments(src, Edition::default());
    if parsed.has_errors() {
        return Err(Error::new(parsed.diagnostics));
    }
    Ok(ferrugo_codegen::emit_file_with_comments(&parsed.node, &Config::default(), comments).code)
}

/// Pretty-prints any AST node with an explicit configuration.
#[must_use]
pub fn to_string_with<T: Emit>(node: &T, config: &Config) -> String {
    ferrugo_codegen::to_string(node, config)
}

/// Walks `node` with a read-only visitor.
pub fn visit<T, V>(node: &T, visitor: &mut V)
where
    T: VisitWith<V>,
    V: Visit,
{
    node.visit_with(visitor);
}

/// Rewrites `node` in place with a mutating visitor.
pub fn visit_mut<T, V>(node: &mut T, visitor: &mut V)
where
    T: VisitMutWith<V>,
    V: VisitMut,
{
    node.visit_mut_with(visitor);
}

/// Transforms `node` with a consuming folder (`T -> T`), the swc-style transform.
#[must_use]
pub fn transform<T, F>(node: T, folder: &mut F) -> T
where
    T: FoldWith<F>,
    F: Fold,
{
    node.fold_with(folder)
}

/// The glob-import surface for codemod and codegen authors.
pub mod prelude {
    pub use crate::{
        Error, Result, parse_block, parse_expr, parse_file, parse_file_recoverable, parse_item, parse_pat,
        parse_stmt, parse_type, to_string,
    };
    pub use ferrugo_ast::{
        Attribute, BinOp, BinOpKind, Block, Crate, Expr, ExprKind, Fn, Ident, Item, ItemKind, Lit, LitKind,
        Local, Param, Pat, PatKind, Path, PathSegment, Stmt, StmtKind, Type, TypeKind, UnOp, UnOpKind,
        Visibility, VisibilityKind,
    };
    pub use ferrugo_common::{Atom, BytePos, DUMMY_SP, Edition, Span, Spanned};
    pub use ferrugo_visit::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};
}

#[cfg(test)]
mod tests {
    use super::{parse_block, parse_expr, parse_item, parse_pat, parse_stmt, parse_type, to_string};

    /// Parse `src` with `parse`, print it, re-parse, and assert the two trees are structurally
    /// equal — the round-trip contract that anchors every grammar feature. `Span` equality is
    /// constant, so derived `PartialEq` compares shape, not source positions.
    fn assert_round_trips<T, F>(src: &str, parse: F)
    where
        T: PartialEq + std::fmt::Debug + ferrugo_codegen::Emit,
        F: Fn(&str) -> crate::Result<T>,
    {
        let first = parse(src).unwrap_or_else(|e| panic!("parse {src:?}: {e:?}"));
        let printed = to_string(&first);
        let second = parse(&printed).unwrap_or_else(|e| panic!("reparse {printed:?}: {e:?}"));
        assert_eq!(first, second, "round-trip changed shape: {src:?} -> {printed:?}");
    }

    #[test]
    fn type_entry_round_trips() {
        for src in ["i32", "&'a [u8]", "Vec<Option<T>>", "(i32, String)", "fn(u8) -> u8"] {
            assert_round_trips(src, parse_type);
        }
    }

    #[test]
    fn pat_entry_round_trips() {
        for src in ["x", "Some(y)", "(a, b)", "[first, .., last]", "1..=5"] {
            assert_round_trips(src, parse_pat);
        }
    }

    #[test]
    fn stmt_entry_round_trips() {
        for src in ["let x = 1;", "foo();", "let y: i32 = add(1, 2);"] {
            assert_round_trips(src, parse_stmt);
        }
    }

    #[test]
    fn block_entry_round_trips() {
        for src in ["{ let x = 1; x }", "{}", "{ foo(); bar() }"] {
            assert_round_trips(src, parse_block);
        }
    }

    #[test]
    fn expr_and_item_entries_round_trip() {
        assert_round_trips("add(1, 2) * 3 - 4", parse_expr);
        assert_round_trips("fn f<T>(a: T) -> T { a }", parse_item);
    }

    #[test]
    fn hrtb_round_trips() {
        // `for<'a>` binders in bare-fn types, bounds, and where-clauses.
        assert_round_trips("for<'a> fn(&'a u8)", parse_type);
        assert_round_trips("for<'a> fn(&'a u8) -> &'a u8", parse_type);
        assert_round_trips("for<'a, 'b> fn(&'a u8, &'b u8)", parse_type);
        for src in [
            "fn f<T>() where T: for<'a> Trait<&'a u8> {}",
            "fn g<F: for<'a> Fn(&'a u8)>(f: F) {}",
            "type B = Box<dyn for<'a> Fn(&'a u8) -> &'a u8>;",
        ] {
            assert_round_trips(src, parse_item);
        }
    }

    #[test]
    fn extern_round_trips_byte_identical() {
        // abi-tagged fns, bare extern fns, and extern crate aliases re-emit verbatim.
        for src in [
            "extern \"C\" fn h() {}",
            "extern \"system\" fn s() {}",
            "extern fn bare() {}",
            "extern \"C\" fn decl();",
            "extern crate a;",
            "extern crate a as b;",
            "unsafe extern \"C\" fn risky() {}",
        ] {
            let item = parse_item(src).unwrap_or_else(|e| panic!("parse {src:?}: {e:?}"));
            assert_eq!(to_string(&item), src, "extern item did not round-trip");
        }
    }

    #[test]
    fn extern_block_round_trips_structurally() {
        // A foreign block of declarations (item-list layout is the Oppen phase's concern).
        for src in [
            "extern \"C\" { fn g(); static S: i32; }",
            "extern { fn n(); }",
            "unsafe extern \"C\" { fn u(); }",
        ] {
            assert_round_trips(src, parse_item);
        }
    }

    #[test]
    fn at_bindings_round_trip() {
        for src in ["x @ Some(y)", "a @ 1..=5", "ref mut n @ Point { x, y }", "whole @ [first, ..]"] {
            assert_round_trips(src, parse_pat);
        }
        assert_round_trips("let x @ Some(y) = opt;", parse_stmt);
    }

    #[test]
    fn qualified_paths_round_trip() {
        for src in ["<T as Trait>::A", "<Vec<T> as I>::A", "<T>::Assoc", "<&'a [u8] as Trait>::Out"] {
            assert_round_trips(src, parse_type);
        }
        // Qualified paths in expression position.
        for src in ["<T>::CONST", "<T as Trait>::method", "<Vec<u8> as Default>::default()"] {
            assert_round_trips(src, parse_expr);
        }
    }

    #[test]
    fn as_ident_rejects_qualified_paths() {
        use ferrugo_ast::TypeKind;
        let plain = parse_type("Foo").unwrap();
        let TypeKind::Path(p) = &plain.kind else { panic!("expected path type") };
        assert!(p.as_ident().is_some(), "plain single-segment path is an ident");

        let qual = parse_type("<T>::Assoc").unwrap();
        let TypeKind::Path(q) = &qual.kind else { panic!("expected path type") };
        assert!(q.as_ident().is_none(), "qualified path must not read as a bare ident");
    }

    #[test]
    fn attributes_in_all_positions_round_trip() {
        for src in [
            "enum E {\n    #[cfg(test)]\n    A,\n    B,\n}",
            "struct S {\n    #[serde(skip)]\n    a: u8,\n}",
        ] {
            assert_round_trips(src, parse_item);
        }
        // Statement, match-arm, and struct-literal-field attributes.
        assert_round_trips("#[cfg(test)] let x = 1;", parse_stmt);
        assert_round_trips("match x { #[cfg(a)] 1 => 2, _ => 3 }", parse_expr);
        assert_round_trips("Foo { a: 1, #[cfg(b)] c: 2 }", parse_expr);
    }

    #[test]
    fn short_calls_never_wrap_but_wide_ones_do() {
        // A short call stays on one line …
        assert_eq!(to_string(&parse_expr("f(1, 2)").unwrap()), "f(1, 2)");
        assert_eq!(to_string(&parse_expr("1 + 2 * 3").unwrap()), "1 + 2 * 3");

        // … while a call whose arguments exceed the 100-column margin wraps one per line and
        // still re-parses to the same AST (layout changes, structure does not).
        let wide = "fn f() { compute(alpha_value, beta_value, gamma_value, delta_value, epsilon_value, zeta_value, eta_value, theta_value); }";
        let out = to_string(&parse_item(wide).unwrap());
        assert!(out.contains("compute(\n"), "wide call did not wrap:\n{out}");
        assert!(out.lines().all(|l| l.len() <= 100), "a line exceeded the margin:\n{out}");
        let reparsed = parse_item(&out).expect("wrapped output re-parses");
        assert_eq!(parse_item(wide).unwrap(), reparsed, "wrapping changed the AST");
    }

    #[test]
    fn trailing_comments_reattach_inline() {
        // A comment on the same line as a statement/item re-emits inline after it, not on
        // the following line (which is what leading-only handling used to produce).
        let out = crate::reformat("fn f() {\n    let x = 1; // note\n    g(); /* call */\n}\n").unwrap();
        assert!(out.contains("let x = 1; // note"), "line trailing comment not inline:\n{out}");
        assert!(out.contains("g(); /* call */"), "block trailing comment not inline:\n{out}");

        let item_out = crate::reformat("fn f() {} // marker\n").unwrap();
        assert!(item_out.contains("fn f() {} // marker"), "item trailing comment not inline:\n{item_out}");
    }

    #[test]
    fn trailing_comment_key_aligns_with_stmt_hi() {
        // If a statement's span ever stopped including its `;`, the trailing comment key
        // (the preceding token's hi, just past `;`) would no longer equal stmt.span.hi and
        // the comment would be silently dropped. This guards that alignment loudly.
        let out = crate::reformat("fn f() {\n    do_thing(); // keep me\n}\n").unwrap();
        assert!(out.contains("do_thing(); // keep me"), "trailing comment lost — span/key drift:\n{out}");

        // A leading comment on the line *above* must still lead, not trail the previous line.
        let out2 = crate::reformat("fn f() {\n    a();\n    // leads b\n    b();\n}\n").unwrap();
        assert!(out2.contains("\n    // leads b\n"), "leading comment wrongly reattached:\n{out2}");
    }

    #[test]
    fn attribute_args_round_trip_byte_identical() {
        // The `args` capture must reproduce delimited, name-value, and bare attributes verbatim.
        for src in [
            "#[derive(Clone, Debug)]\nstruct S;",
            "#[cfg(test)]\nfn t() {}",
            "#[inline]\nfn h() {}",
        ] {
            let item = parse_item(src).unwrap_or_else(|e| panic!("parse {src:?}: {e:?}"));
            assert_eq!(to_string(&item), src, "attribute did not round-trip");
        }
    }
}
