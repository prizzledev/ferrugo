//! # ferrugo_parser
//!
//! A from-scratch parser turning Rust source into the [`ferrugo_ast`] AST. It combines
//! recursive descent (items, statements, types, patterns) with a Pratt expression parser
//! driven by the precedence tables in `ferrugo_ast`.
//!
//! Parsing is recoverable: malformed input yields diagnostics plus a best-effort AST with
//! `Err` recovery nodes, never a panic. Convenience entry points return a [`Parsed<T>`]
//! pairing the node with the collected diagnostics.
//!
//! ```
//! use ferrugo_common::Edition;
//! let parsed = ferrugo_parser::parse_file("fn answer() -> i32 { 42 }", Edition::Edition2024);
//! assert!(!parsed.has_errors());
//! assert_eq!(parsed.node.items.len(), 1);
//! ```
//!
//! This is the P1 vertical-slice grammar (free functions, blocks, `let`, and the core
//! expression grammar). Later phases widen it to the complete Rust grammar.

mod parser;

pub use parser::Parser;

use ferrugo_ast::{Block, Crate, Expr, Item, Pat, Stmt, Type};
use ferrugo_common::{BytePos, Diagnostic, Edition, Handler, SingleThreadedComments};

/// A parsed node paired with the diagnostics produced while parsing it.
#[derive(Clone, Debug)]
pub struct Parsed<T> {
    pub node: T,
    pub diagnostics: Vec<Diagnostic>,
}

impl<T> Parsed<T> {
    /// Whether any error-level diagnostic was produced.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(Diagnostic::is_error)
    }

    /// The collected diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Consumes the result, returning just the node.
    #[must_use]
    pub fn into_node(self) -> T {
        self.node
    }

    /// Borrows the node.
    #[must_use]
    pub fn node(&self) -> &T {
        &self.node
    }
}

/// Parses a whole source file into a [`Crate`].
#[must_use]
pub fn parse_file(src: &str, edition: Edition) -> Parsed<Crate> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_crate();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

/// Parses a whole source file, also returning the comment side-table for codegen that
/// must preserve comments.
#[must_use]
pub fn parse_file_with_comments(src: &str, edition: Edition) -> (Parsed<Crate>, SingleThreadedComments) {
    let mut handler = Handler::new();
    let comments = SingleThreadedComments::new();
    let tokens = ferrugo_lexer::tokenize(src, BytePos(0), &mut handler, &comments);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_crate();
    (Parsed { node, diagnostics: handler.into_diagnostics() }, comments)
}

/// Parses a single expression.
#[must_use]
pub fn parse_expr(src: &str, edition: Edition) -> Parsed<Expr> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_expr_entry();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

/// Parses a single item.
#[must_use]
pub fn parse_item(src: &str, edition: Edition) -> Parsed<Item> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_item_entry();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

/// Parses a single type.
#[must_use]
pub fn parse_type(src: &str, edition: Edition) -> Parsed<Type> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_type_entry();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

/// Parses a single pattern.
#[must_use]
pub fn parse_pat(src: &str, edition: Edition) -> Parsed<Pat> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_pat_entry();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

/// Parses a single statement.
#[must_use]
pub fn parse_stmt(src: &str, edition: Edition) -> Parsed<Stmt> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_stmt_entry();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

/// Parses a single brace-delimited block.
#[must_use]
pub fn parse_block(src: &str, edition: Edition) -> Parsed<Block> {
    let mut handler = Handler::new();
    let tokens = ferrugo_lexer::tokenize_only(src, BytePos(0), &mut handler);
    let node = Parser::new(&tokens, src, BytePos(0), edition, &mut handler).parse_block_entry();
    Parsed { node, diagnostics: handler.into_diagnostics() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrugo_ast::{ExprKind, ItemKind, StmtKind};

    fn ed() -> Edition {
        Edition::Edition2024
    }

    #[test]
    fn parses_a_function() {
        let parsed = parse_file("fn add(a: i32, b: i32) -> i32 { a + b }", ed());
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
        assert_eq!(parsed.node.items.len(), 1);
        let ItemKind::Fn(f) = &parsed.node.items[0].kind else { panic!("expected fn") };
        assert_eq!(f.ident.name, "add");
        assert_eq!(f.inputs.len(), 2);
        assert!(f.output.is_some());
        assert!(f.body.is_some());
    }

    #[test]
    fn precedence_is_respected() {
        // `1 + 2 * 3` must parse as `1 + (2 * 3)`.
        let parsed = parse_expr("1 + 2 * 3", ed());
        assert!(!parsed.has_errors());
        let ExprKind::Binary(op, _l, r) = &parsed.node.kind else { panic!("expected binary") };
        assert_eq!(op.node, ferrugo_ast::BinOpKind::Add);
        // The right operand is the `2 * 3` multiplication.
        assert!(matches!(&r.kind, ExprKind::Binary(o, ..) if o.node == ferrugo_ast::BinOpKind::Mul));
    }

    #[test]
    fn left_associativity() {
        // `1 - 2 - 3` must parse as `(1 - 2) - 3`.
        let parsed = parse_expr("1 - 2 - 3", ed());
        let ExprKind::Binary(_op, l, _r) = &parsed.node.kind else { panic!("expected binary") };
        assert!(matches!(&l.kind, ExprKind::Binary(..)), "left operand should be the nested subtraction");
    }

    #[test]
    fn call_and_arithmetic() {
        let parsed = parse_expr("add(1, 2) * 3 - 4", ed());
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
        // Top level is `(add(1,2) * 3) - 4`.
        let ExprKind::Binary(op, l, _r) = &parsed.node.kind else { panic!("expected binary") };
        assert_eq!(op.node, ferrugo_ast::BinOpKind::Sub);
        assert!(matches!(&l.kind, ExprKind::Binary(o, ..) if o.node == ferrugo_ast::BinOpKind::Mul));
    }

    #[test]
    fn let_and_tail_expression() {
        let parsed = parse_file("fn f() { let x = 1; x }", ed());
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
        let ItemKind::Fn(f) = &parsed.node.items[0].kind else { panic!() };
        let body = f.body.as_ref().expect("body");
        assert_eq!(body.stmts.len(), 2);
        assert!(matches!(body.stmts[0].kind, StmtKind::Local(_)));
        assert!(matches!(body.stmts[1].kind, StmtKind::Expr(_)), "last stmt is the tail value");
    }

    #[test]
    fn recovers_and_reports_multiple_errors() {
        // Two malformed items; the parser should not panic and should report errors.
        let parsed = parse_file("fn a( { } fn b() {}", ed());
        assert!(parsed.has_errors());
        // It still recovered enough to find both functions.
        assert!(parsed.node.items.len() >= 2);
    }

    #[test]
    fn small_fns_avoid_heap_allocation_for_their_lists() {
        // The SmallVec speed pass: a function whose parameter list and body fit inline incurs
        // no heap allocation for those lists (`spilled()` is false). This is the deterministic
        // form of the allocation-reduction win, independent of benchmark noise.
        let parsed = parse_file("fn add(a: i32, b: i32) -> i32 { let s = a + b; s }", ed());
        let ItemKind::Fn(f) = &parsed.node.items[0].kind else { panic!("expected fn") };
        assert!(!f.inputs.spilled(), "2 params should stay inline (no heap alloc)");
        let body = f.body.as_ref().expect("body");
        assert!(!body.stmts.spilled(), "a 2-statement body should stay inline (no heap alloc)");

        // A larger body spills to the heap, exactly as a Vec always would — correctness intact.
        let big = parse_file("fn f() { a(); b(); c(); d(); e(); }", ed());
        let ItemKind::Fn(f) = &big.node.items[0].kind else { panic!("expected fn") };
        assert!(f.body.as_ref().unwrap().stmts.spilled(), "5 statements exceed the inline buffer");
    }
}
