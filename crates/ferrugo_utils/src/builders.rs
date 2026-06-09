//! Concise AST constructors. Every builder spans its nodes with `DUMMY_SP` — synthesized
//! nodes have no source location, and span equality is constant so this is structurally
//! correct (see [`ferrugo_common::Span`]).
//!
//! These complement the four AST-level constructors ([`Ident::new`]/[`Ident::from_str`],
//! [`Path::from_ident`], [`Expr::new`]); higher-level sugar lives here so `ferrugo_ast`
//! stays minimal.

use ferrugo_ast::{
    BinOp, BinOpKind, BindingMode, Block, Expr, ExprKind, Ident, Lit, LitKind, Local, Pat, PatKind, Path,
    PathSegment, Stmt, StmtKind, Type, TypeKind,
};
use ferrugo_common::{Atom, DUMMY_SP};

/// An identifier.
#[must_use]
pub fn ident(name: &str) -> Ident {
    Ident::from_str(name, DUMMY_SP)
}

/// One path segment with no generic arguments.
#[must_use]
fn segment(name: &str) -> PathSegment {
    PathSegment { span: DUMMY_SP, ident: ident(name), args: None }
}

/// A path from dotted/`::`-separated parts, e.g. `path(&["std", "vec", "Vec"])`.
#[must_use]
pub fn path(parts: &[&str]) -> Path {
    Path { span: DUMMY_SP, segments: parts.iter().map(|p| segment(p)).collect(), qself: None }
}

/// A path expression, e.g. `path_expr(&["foo"])` for `foo`.
#[must_use]
pub fn path_expr(parts: &[&str]) -> Expr {
    Expr::new(ExprKind::Path(path(parts)), DUMMY_SP)
}

/// A path type, e.g. `ty_path(&["i32"])`.
#[must_use]
pub fn ty_path(parts: &[&str]) -> Type {
    Type { span: DUMMY_SP, kind: TypeKind::Path(path(parts)) }
}

/// An integer literal expression.
#[must_use]
pub fn int(value: i64) -> Expr {
    Expr::new(ExprKind::Lit(Lit { span: DUMMY_SP, kind: LitKind::Int, symbol: Atom::new(&value.to_string()), suffix: None }), DUMMY_SP)
}

/// A string literal expression (the content, unescaped).
#[must_use]
pub fn string(content: &str) -> Expr {
    Expr::new(ExprKind::Lit(Lit { span: DUMMY_SP, kind: LitKind::Str, symbol: Atom::new(content), suffix: None }), DUMMY_SP)
}

/// A boolean literal expression.
#[must_use]
pub fn boolean(value: bool) -> Expr {
    let symbol = if value { Atom::new("true") } else { Atom::new("false") };
    Expr::new(ExprKind::Lit(Lit { span: DUMMY_SP, kind: LitKind::Bool, symbol, suffix: None }), DUMMY_SP)
}

/// A function call `callee(args)`.
#[must_use]
pub fn call(callee: Expr, args: Vec<Expr>) -> Expr {
    Expr::new(ExprKind::Call(Box::new(callee), args), DUMMY_SP)
}

/// A method call `receiver.method(args)`.
#[must_use]
pub fn method_call(receiver: Expr, method: &str, args: Vec<Expr>) -> Expr {
    Expr::new(ExprKind::MethodCall(Box::new(receiver), ident(method), args), DUMMY_SP)
}

/// A field access `receiver.field`.
#[must_use]
pub fn field(receiver: Expr, field: &str) -> Expr {
    Expr::new(ExprKind::Field(Box::new(receiver), ident(field)), DUMMY_SP)
}

/// A binary operation `lhs OP rhs`.
#[must_use]
pub fn binary(op: BinOpKind, lhs: Expr, rhs: Expr) -> Expr {
    Expr::new(ExprKind::Binary(BinOp { node: op, span: DUMMY_SP }, Box::new(lhs), Box::new(rhs)), DUMMY_SP)
}

/// A reference `&expr` / `&mut expr`.
#[must_use]
pub fn reference(mutable: bool, expr: Expr) -> Expr {
    Expr::new(ExprKind::Ref(mutable, Box::new(expr)), DUMMY_SP)
}

/// A binding pattern `name` (no `ref`/`mut`).
#[must_use]
pub fn bind(name: &str) -> Pat {
    Pat { span: DUMMY_SP, kind: PatKind::Ident(BindingMode::default(), ident(name), None) }
}

/// A `let name = init;` statement.
#[must_use]
pub fn let_stmt(name: &str, init: Expr) -> Stmt {
    let local = Local { span: DUMMY_SP, pat: bind(name), ty: None, init: Some(Box::new(init)), else_block: None };
    Stmt { span: DUMMY_SP, attrs: Vec::new(), kind: StmtKind::Local(Box::new(local)) }
}

/// A `expr;` statement.
#[must_use]
pub fn semi(expr: Expr) -> Stmt {
    Stmt { span: DUMMY_SP, attrs: Vec::new(), kind: StmtKind::Semi(Box::new(expr)) }
}

/// A brace block from statements.
#[must_use]
pub fn block(stmts: Vec<Stmt>) -> Block {
    Block { span: DUMMY_SP, stmts: stmts.into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrugo_codegen::{Config, to_string};

    fn s<T: ferrugo_codegen::Emit>(node: &T) -> String {
        to_string(node, &Config::default())
    }

    #[test]
    fn leaf_builders_emit() {
        assert_eq!(s(&path_expr(&["std", "mem", "swap"])), "std::mem::swap");
        assert_eq!(s(&ty_path(&["i32"])), "i32");
        assert_eq!(s(&int(42)), "42");
        assert_eq!(s(&string("hi")), "\"hi\"");
        assert_eq!(s(&boolean(true)), "true");
    }

    #[test]
    fn compound_builders_emit() {
        assert_eq!(s(&call(path_expr(&["f"]), vec![int(1), int(2)])), "f(1, 2)");
        assert_eq!(s(&method_call(path_expr(&["v"]), "len", vec![])), "v.len()");
        assert_eq!(s(&field(path_expr(&["p"]), "x")), "p.x");
        assert_eq!(s(&binary(BinOpKind::Add, int(1), int(2))), "1 + 2");
        assert_eq!(s(&reference(true, path_expr(&["v"]))), "&mut v");
    }

    #[test]
    fn stmt_builders_emit() {
        assert_eq!(s(&let_stmt("x", int(1))), "let x = 1;");
        assert_eq!(s(&semi(call(path_expr(&["f"]), vec![]))), "f();");
        assert_eq!(s(&bind("y")), "y");
        let b = block(vec![let_stmt("x", int(1)), semi(call(path_expr(&["g"]), vec![path_expr(&["x"])]))]);
        assert_eq!(s(&b), "{\n    let x = 1;\n    g(x);\n}");
    }
}
