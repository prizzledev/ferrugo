//! End-to-end tests for the `quote!` family: the macros must build exactly the AST that
//! parsing the equivalent source produces (asserted span-insensitively, since `Span` equality
//! is constant), and `#holes` must splice captured expressions structurally.

use ferrugo::{parse_expr, quote_expr, quote_item, quote_stmt, quote_type};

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
