//! End-to-end tests for the `quote!` family: the macros must build exactly the AST that
//! parsing the equivalent source produces (asserted span-insensitively, since `Span` equality
//! is constant), and `#holes` must splice captured expressions structurally.

use ferrugo::{
    parse_expr, parse_pat, parse_type, quote_expr, quote_item, quote_pat, quote_stmt, quote_type,
};

#[test]
fn quote_expr_without_holes_equals_parsed() {
    let built = quote_expr!(1 + 2 * 3);
    let parsed = parse_expr("1 + 2 * 3").unwrap();
    assert_eq!(built, parsed);
}

#[test]
fn quote_expr_splices_a_hole() {
    let x = parse_expr("a * b").unwrap();
    let built = quote_expr!(1 + #x);
    // The hole is spliced as a sub-expression: same AST as parsing `1 + (a * b)`.
    let expected = parse_expr("1 + a * b").unwrap();
    assert_eq!(built, expected);
}

#[test]
fn quote_expr_splices_a_hole_in_a_call_argument() {
    let arg = parse_expr("y + 1").unwrap();
    let built = quote_expr!(f(0, #arg, 2));
    let expected = parse_expr("f(0, y + 1, 2)").unwrap();
    assert_eq!(built, expected);
}

#[test]
fn quote_expr_uses_the_same_hole_twice() {
    let x = parse_expr("v").unwrap();
    let y = parse_expr("v").unwrap();
    let built = quote_expr!(#x + #y);
    let expected = parse_expr("v + v").unwrap();
    assert_eq!(built, expected);
}

#[test]
fn quote_stmt_and_item_build_the_expected_ast() {
    let init = parse_expr("compute()").unwrap();
    let stmt = quote_stmt!(let result = #init;);
    assert_eq!(stmt, ferrugo::parse_stmt("let result = compute();").unwrap());

    let body = parse_expr("a + b").unwrap();
    let item = quote_item!(fn add() -> i32 { #body });
    assert_eq!(item, ferrugo::parse_item("fn add() -> i32 { a + b }").unwrap());
}

#[test]
fn quote_type_without_holes() {
    let built = quote_type!(Vec<Option<u8>>);
    assert_eq!(built, ferrugo::parse_type("Vec<Option<u8>>").unwrap());
}

#[test]
fn quoted_node_round_trips_through_codegen() {
    let x = parse_expr("n - 1").unwrap();
    let built = quote_expr!(factorial(#x));
    assert_eq!(ferrugo::to_string(&built), "factorial(n - 1)");
}

#[test]
fn repetition_builds_an_array_from_an_iterable() {
    let xs = vec![parse_expr("a").unwrap(), parse_expr("b").unwrap()];
    let built = quote_expr!([#(#xs),*]);
    assert_eq!(built, parse_expr("[a, b]").unwrap());
}

#[test]
fn repetition_fills_call_arguments() {
    let args = vec![parse_expr("1").unwrap(), parse_expr("x + 1").unwrap(), parse_expr("z").unwrap()];
    let built = quote_expr!(f(#(#args),*));
    assert_eq!(built, parse_expr("f(1, x + 1, z)").unwrap());
}

#[test]
fn repetition_over_an_empty_iterable_is_empty() {
    let xs: Vec<ferrugo::ast::Expr> = Vec::new();
    let built = quote_expr!([#(#xs),*]);
    assert_eq!(built, parse_expr("[]").unwrap());
}

#[test]
fn repetition_with_a_nontrivial_inner_template() {
    // Each element is wrapped in `g(..)` before being collected into the array.
    let xs = vec![parse_expr("a").unwrap(), parse_expr("b").unwrap()];
    let built = quote_expr!([#(g(#xs)),*]);
    assert_eq!(built, parse_expr("[g(a), g(b)]").unwrap());
}

#[test]
fn repetition_mixed_with_a_fixed_argument() {
    let args = vec![parse_expr("a").unwrap(), parse_expr("b").unwrap()];
    let built = quote_expr!(f(0, #(#args),*));
    assert_eq!(built, parse_expr("f(0, a, b)").unwrap());
}

#[test]
fn type_hole_splices_a_type() {
    let elem = parse_type("u8").unwrap();
    let built = quote_type!(Vec<#elem>);
    assert_eq!(built, parse_type("Vec<u8>").unwrap());
}

#[test]
fn pat_hole_splices_a_pattern() {
    let inner = parse_pat("y").unwrap();
    let built = quote_pat!(Some(#inner));
    assert_eq!(built, parse_pat("Some(y)").unwrap());
}

#[test]
fn repetition_builds_a_tuple() {
    // `(#(#xs),*)` parses as a parenthesised expr; the engine promotes it to a tuple.
    let two = vec![parse_expr("a").unwrap(), parse_expr("b").unwrap()];
    assert_eq!(quote_expr!((#(#two),*)), parse_expr("(a, b)").unwrap());

    let three = vec![parse_expr("a").unwrap(), parse_expr("b").unwrap(), parse_expr("c").unwrap()];
    assert_eq!(quote_expr!((#(#three),*)), parse_expr("(a, b, c)").unwrap());

    let empty: Vec<ferrugo::ast::Expr> = Vec::new();
    assert_eq!(quote_expr!((#(#empty),*)), parse_expr("()").unwrap());
}

#[test]
fn repetition_round_trips_through_codegen() {
    let xs = vec![parse_expr("a").unwrap(), parse_expr("b + 1").unwrap()];
    let built = quote_expr!([#(#xs),*]);
    assert_eq!(ferrugo::to_string(&built), "[a, b + 1]");
}
