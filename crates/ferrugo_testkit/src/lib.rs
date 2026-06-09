//! # ferrugo_testkit
//!
//! Verification helpers shared across the workspace's tests. The centrepiece is the
//! **round-trip** property: parsing source, pretty-printing the AST, and re-parsing must
//! yield a *structurally identical* AST. Because spans compare constant-equal, AST
//! equality (`==`) is already structural, which makes this check cheap and precise.
//!
//! This crate is `publish = false` — it is test-only infrastructure.

use ferrugo_ast::Crate;
use ferrugo_codegen::{Config, emit_file};
use ferrugo_common::Edition;
use ferrugo_parser::parse_file;

/// The default edition used by the assertion helpers.
pub const EDITION: Edition = Edition::Edition2024;

/// The three stages of a round trip: the original AST, the printed source, and the AST
/// recovered by re-parsing that source.
#[derive(Debug)]
pub struct RoundTrip {
    pub original: Crate,
    pub printed: String,
    pub reparsed: Crate,
}

/// Parses `src`, pretty-prints it, and re-parses the output.
///
/// # Panics
///
/// Panics if either parse produces an error diagnostic — round-trip only makes sense for
/// inputs that parse cleanly.
#[must_use]
pub fn round_trip(src: &str, edition: Edition) -> RoundTrip {
    let first = parse_file(src, edition);
    assert!(!first.has_errors(), "input did not parse cleanly:\n{src}\n{:#?}", first.diagnostics);

    let printed = emit_file(&first.node, &Config::default()).code;

    let second = parse_file(&printed, edition);
    assert!(
        !second.has_errors(),
        "pretty-printed output did not parse cleanly:\n--- printed ---\n{printed}\n--- diagnostics ---\n{:#?}",
        second.diagnostics
    );

    RoundTrip { original: first.node, printed, reparsed: second.node }
}

/// Asserts that `src` round-trips structurally: `parse → print → parse` preserves the AST.
///
/// # Panics
///
/// Panics if the input fails to parse, the printed output fails to parse, or the two ASTs
/// differ structurally.
pub fn assert_structural_idempotent(src: &str) {
    let rt = round_trip(src, EDITION);
    assert!(
        rt.original == rt.reparsed,
        "round-trip changed the AST.\n--- input ---\n{src}\n--- printed ---\n{}\n--- original ---\n{:#?}\n--- reparsed ---\n{:#?}",
        rt.printed,
        rt.original,
        rt.reparsed
    );
}

/// Asserts that parsing and re-printing `src` never panics, returning the number of
/// diagnostics produced on the initial parse. Intended for fuzz-style and corpus inputs
/// that may be malformed.
pub fn assert_no_panic(src: &str) -> usize {
    let parsed = parse_file(src, EDITION);
    let printed = emit_file(&parsed.node, &Config::default()).code;
    // Re-parsing the printed output must also not panic.
    let _ = parse_file(&printed, EDITION);
    parsed.diagnostics.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_inputs_round_trip() {
        assert_structural_idempotent("fn answer() -> i32 { 42 }");
        assert_structural_idempotent("fn f(a: i32, b: i32) -> i32 { a + b * 2 - 1 }");
        assert_structural_idempotent("fn g() { let x = h(1, 2); k(x); }");
    }

    #[test]
    fn precedence_round_trips_without_drift() {
        // If the parser and printer disagreed on precedence, this would change shape.
        assert_structural_idempotent("fn m() -> i32 { 1 - 2 - 3 + 4 * 5 }");
        assert_structural_idempotent("fn m() -> i32 { (1 - 2) - (3 + 4) }");
    }

    #[test]
    fn comments_are_preserved_through_codegen() {
        use ferrugo_codegen::emit_file_with_comments;
        use ferrugo_parser::parse_file_with_comments;

        let src = "\
// file header comment
/// doc on the function
fn main() {
    // a leading line comment
    let x = compute();
    /* block comment */
    use_it(x);
}
";
        let (parsed, comments) = parse_file_with_comments(src, EDITION);
        assert!(!parsed.has_errors(), "{:#?}", parsed.diagnostics);
        let out = emit_file_with_comments(&parsed.node, &Config::default(), comments).code;

        for expected in ["// file header comment", "/// doc on the function", "// a leading line comment", "/* block comment */"] {
            assert!(out.contains(expected), "missing {expected:?} in:\n{out}");
        }
        // The output with comments must still parse cleanly.
        let reparsed = ferrugo_parser::parse_file(&out, EDITION);
        assert!(!reparsed.has_errors(), "comment-preserving output did not re-parse:\n{out}");
    }

    #[test]
    fn malformed_input_does_not_panic() {
        let n = assert_no_panic("fn ( { ) } broken +++");
        assert!(n > 0, "malformed input should report diagnostics");
    }

    #[test]
    fn labeled_loops_round_trip() {
        assert_structural_idempotent("fn f() { 'outer: loop { break 'outer; } }");
        assert_structural_idempotent("fn f() { 'a: while c() { continue 'a; } }");
        assert_structural_idempotent("fn f(v: V) { 'l: for x in v { if done(x) { break 'l; } } }");
        assert_structural_idempotent("fn f() -> i32 { 'b: loop { break 'b 42; } }");
        assert_structural_idempotent("fn f() { 'block: { do_thing(); } }");
    }

    #[test]
    fn control_flow_and_postfix_round_trip() {
        assert_structural_idempotent("fn f(v: i32) -> i32 { if v > 0 { v } else { -v } }");
        assert_structural_idempotent("fn f() { while cond() { step(); } }");
        assert_structural_idempotent("fn f() { loop { break; } }");
        assert_structural_idempotent("fn f(x: i32) -> i32 { return x + 1; }");
    }

    #[test]
    fn references_and_method_chains_round_trip() {
        assert_structural_idempotent("fn f() { let y = &mut x; }");
        assert_structural_idempotent("fn f() { a.b.c(); }");
        assert_structural_idempotent("fn f() { obj.method(1, 2).other(); }");
        assert_structural_idempotent("fn f() { arr[i].field; }");
        assert_structural_idempotent("fn f() { tup.0; }");
    }

    #[test]
    fn else_if_chains_round_trip() {
        assert_structural_idempotent("fn f(n: i32) -> i32 { if n > 0 { 1 } else if n < 0 { 2 } else { 3 } }");
    }

    #[test]
    fn block_like_statement_does_not_absorb_following_expression() {
        // `if c { a } else { b }` is a statement; `-x` below is a separate statement, not
        // `(if ...) - x`. If the parser got this wrong, the round trip would change shape.
        assert_structural_idempotent("fn f(c: i32, x: i32) { if c > 0 { g(); } else { h(); } -x; }");
    }

    #[test]
    fn structs_round_trip() {
        assert_structural_idempotent("struct Unit;");
        assert_structural_idempotent("struct Pair(i32, i32);");
        assert_structural_idempotent("struct Point { x: i32, y: i32 }");
        assert_structural_idempotent("pub struct Wrapper { pub inner: i32 }");
    }

    #[test]
    fn enums_round_trip() {
        assert_structural_idempotent("enum Dir { North, South, East, West }");
        assert_structural_idempotent("enum Shape { Circle(i32), Rect { w: i32, h: i32 }, Empty }");
        assert_structural_idempotent("enum Code { Ok = 0, Err = 1 }");
    }

    #[test]
    fn consts_statics_aliases_round_trip() {
        assert_structural_idempotent("const MAX: i32 = 100;");
        assert_structural_idempotent("static mut COUNTER: i32 = 0;");
        assert_structural_idempotent("type Id = i32;");
    }

    #[test]
    fn generic_arguments_round_trip() {
        assert_structural_idempotent("fn f(v: Vec<i32>) {}");
        assert_structural_idempotent("fn f(m: HashMap<String, i32>) {}");
        // Nested generics close with `>>`, exercising the token splitter.
        assert_structural_idempotent("fn f() -> Vec<Vec<i32>> { make() }");
        assert_structural_idempotent("fn f() -> Option<Box<Vec<i32>>> { none() }");
        assert_structural_idempotent("fn f(r: Result<T, E>) {}");
        assert_structural_idempotent("struct Holder { items: Vec<Option<i32>>, lookup: HashMap<i32, String> }");
    }

    #[test]
    fn generic_parameters_round_trip() {
        assert_structural_idempotent("fn id<T>(x: T) -> T { x }");
        assert_structural_idempotent("fn f<'a, T>(x: &'a T) {}");
        assert_structural_idempotent("struct Wrapper<T> { value: T }");
        assert_structural_idempotent("enum Either<L, R> { Left(L), Right(R) }");
        assert_structural_idempotent("type Pair<A, B> = (A, B);");
        assert_structural_idempotent("struct Buffer<const N: usize> { data: [u8; N] }");
    }

    #[test]
    fn bounds_and_where_clauses_round_trip() {
        assert_structural_idempotent("fn print<T: Display>(x: T) {}");
        assert_structural_idempotent("fn print<T: Display + Clone>(x: T) {}");
        assert_structural_idempotent("fn f<T>(x: T) where T: Display + Clone {}");
        assert_structural_idempotent("struct S<T> where T: Ord { items: Vec<T> }");
        assert_structural_idempotent("fn longest<'a>(x: &'a str, y: &'a str) -> &'a str where 'a: 'a { x }");
    }

    #[test]
    fn turbofish_round_trips() {
        assert_structural_idempotent("fn f() { let v = Vec::<i32>::new(); }");
        assert_structural_idempotent("fn f() { collect::<Vec<i32>>(); }");
    }

    #[test]
    fn lifetime_and_const_generic_args_round_trip() {
        assert_structural_idempotent("fn f(x: Ref<'a, i32>) {}");
        assert_structural_idempotent("fn f(a: Array<i32, 4>) {}");
    }

    #[test]
    fn reference_and_compound_types_round_trip() {
        assert_structural_idempotent("fn f(s: &str) {}");
        assert_structural_idempotent("fn f(s: &mut i32) {}");
        assert_structural_idempotent("fn f(s: &'a Thing) {}");
        assert_structural_idempotent("fn f(p: *const i32, q: *mut u8) {}");
        assert_structural_idempotent("fn f(s: &[u8]) {}");
        assert_structural_idempotent("fn f(a: [i32; 4]) {}");
        assert_structural_idempotent("struct S { data: &'static mut [u8], buf: [u8; 256] }");
    }

    #[test]
    fn assignment_and_range_round_trip() {
        assert_structural_idempotent("fn f(a: i32) { x = a; }");
        assert_structural_idempotent("fn f() { obj.field = compute(); }");
        assert_structural_idempotent("fn f() { arr[i] = 0; }");
        assert_structural_idempotent("fn f() { let r = 0..10; }");
        assert_structural_idempotent("fn f() { let r = 0..=n; }");
        assert_structural_idempotent("fn f(v: V) { for i in 0..len { use_it(i); } }");
        assert_structural_idempotent("fn f(v: V) -> S { v[a..b] }");
        assert_structural_idempotent("fn f(v: V) -> S { v[..] }");
        assert_structural_idempotent("fn f() { x = y = z; }");
    }

    #[test]
    fn item_macros_and_macro_rules_round_trip() {
        assert_structural_idempotent("thread_local! { static X: i32 = 0; }");
        assert_structural_idempotent("lazy_static!(static ref Y: i32 = 1;);");
        assert_structural_idempotent("macro_rules! my_vec { () => { Vec::new() }; ($x:expr) => { foo($x) }; }");
        assert_structural_idempotent("mod m { thread_local! { static Z: i32 = 0; } fn f() {} }");
    }

    #[test]
    fn macro_invocations_round_trip() {
        assert_structural_idempotent("fn f() { println!(\"hello {}\", name); }");
        assert_structural_idempotent("fn f() -> V { vec![1, 2, 3] }");
        assert_structural_idempotent("fn f() { assert_eq!(a, b); }");
        // Nested delimiters inside the macro body are balanced correctly.
        assert_structural_idempotent("fn f() -> V { vec![(1, 2), [3, 4], foo(5)] }");
        assert_structural_idempotent("fn f() -> S { format!(\"{}-{}\", x, y) }");
        assert_structural_idempotent("fn f() { m!{ a + b }; }");
    }

    #[test]
    fn binding_modes_round_trip() {
        assert_structural_idempotent("fn f() { let mut total = 0; }");
        assert_structural_idempotent("fn f(o: O) { match o { Some(ref x) => g(x), Some(mut y) => h(y), None => {} } }");
        assert_structural_idempotent("fn f(items: V) { for &value in items { use_it(value); } }");
    }

    #[test]
    fn representative_module_round_trips() {
        // A dense module touching most of the grammar at once.
        assert_structural_idempotent(
            "impl<T> Point<T> where T: Clone + Display {\n\
             fn relocate(&mut self, x: T, y: T) { self.x = x; self.y = y; }\n\
             fn mapped(&self, data: &[i32]) -> i32 {\n\
             let mut total = 0;\n\
             for &v in data { total += v as i64 as i32; }\n\
             let m = data.iter().map(|x| x * 2).filter(|x| *x > 0);\n\
             total + compute(&Point { x: 1, y: 2 }, 0..data.len())\n\
             }\n\
             }",
        );
    }

    #[test]
    fn struct_literals_round_trip() {
        assert_structural_idempotent("fn f() -> P { Point { x: 1, y: 2 } }");
        assert_structural_idempotent("fn f(x: i32, y: i32) -> P { Point { x, y } }");
        assert_structural_idempotent("fn f(b: P) -> P { Point { x: 1, ..b } }");
        assert_structural_idempotent("fn f() -> P { Empty {} }");
        assert_structural_idempotent("fn f() -> P { ns::Outer { inner: Inner { v: 1 } } }");
    }

    #[test]
    fn no_struct_literal_in_condition() {
        // `if cond { .. }` must read `cond` as the condition, not `cond { .. }` as a struct
        // literal. With the restriction, this is a plain if over a path condition.
        assert_structural_idempotent("fn f(cond: bool) { if cond { g(); } }");
        assert_structural_idempotent("fn f(items: V) { for x in items { g(x); } }");
        assert_structural_idempotent("fn f(s: S) { match s { _ => {} } }");
        // But inside parens / call args, struct literals are allowed again.
        assert_structural_idempotent("fn f() { if check(Point { x: 1 }) { g(); } }");
    }

    #[test]
    fn tuples_arrays_try_closures_round_trip() {
        assert_structural_idempotent("fn f() -> T { (1, 2, 3) }");
        assert_structural_idempotent("fn f() -> T { (1,) }");
        assert_structural_idempotent("fn f() { g(()); }");
        assert_structural_idempotent("fn f() -> A { [1, 2, 3] }");
        assert_structural_idempotent("fn f() -> A { [0; 16] }");
        assert_structural_idempotent("fn f() -> i32 { compute()? }");
        assert_structural_idempotent("fn f() -> i32 { a.b()?.c()? }");
        assert_structural_idempotent("fn f() { let g = |x| x + 1; }");
        assert_structural_idempotent("fn f() { let g = |x: i32, y: i32| -> i32 { x + y }; }");
        assert_structural_idempotent("fn f() { let g = move || compute(); }");
        assert_structural_idempotent("fn f(v: V) { v.map(|x| x * 2); }");
    }

    #[test]
    fn compound_assignment_and_cast_round_trip() {
        assert_structural_idempotent("fn f() { x += 1; y -= 2; z *= 3; }");
        assert_structural_idempotent("fn f() { mask &= 1; flags |= 2; bits ^= 3; shifted <<= 4; back >>= 5; }");
        assert_structural_idempotent("fn f(x: i64) -> i32 { x as i32 }");
        // Cast binds tighter than `*` and looser than unary `-`.
        assert_structural_idempotent("fn f(a: i32, b: i32) -> i32 { a as i64 * b as i64 }");
        assert_structural_idempotent("fn f(p: P) -> usize { p as *const u8 as usize }");
    }

    #[test]
    fn corpus_driven_constructs_round_trip() {
        // let-else
        assert_structural_idempotent("fn f(o: O) { let Some(x) = o else { return; }; g(x); }");
        // trait objects, impl Trait, fn pointers, Fn-sugar, ?Sized
        assert_structural_idempotent("fn f(s: &mut dyn Iterator<Item = i32>) {}");
        assert_structural_idempotent("fn f() -> impl Iterator<Item = i32> { make() }");
        assert_structural_idempotent("fn f(g: fn(i32, i32) -> i32) {}");
        assert_structural_idempotent("fn apply<F: FnOnce(&mut S) -> i32>(f: F) {}");
        assert_structural_idempotent("fn f<T: ?Sized>(x: &T) {}");
        // nested item statements
        assert_structural_idempotent("fn f() -> i32 { static N: i32 = 5; const M: i32 = 6; fn g() {} N + M }");
        // slice patterns
        assert_structural_idempotent("fn f(s: S) -> i32 { match s { [only] => 1, [a, b] => 2, _ => 0 } }");
        // variant + field attributes
        assert_structural_idempotent("enum E { #[default] A, B }");
        assert_structural_idempotent("struct S { #[serde] x: i32, y: i32 }");
        // char-tuple match arms back to back (the postfix-after-block bug)
        assert_structural_idempotent("fn f(a: C, b: C) { match (a, b) { ('/', '*') => { x(); } ('*', '/') => { y(); } _ => {} } }");
    }

    #[test]
    fn fn_impl_trait_qualifiers_round_trip() {
        assert_structural_idempotent("async fn fetch() -> T { get().await }");
        assert_structural_idempotent("const fn sq(x: i32) -> i32 { x * x }");
        assert_structural_idempotent("unsafe fn raw() {}");
        assert_structural_idempotent("pub const async unsafe fn everything() {}");
        assert_structural_idempotent("unsafe trait Send {}");
        assert_structural_idempotent("unsafe impl Send for T {}");
        assert_structural_idempotent("impl S { async fn method(&self) -> i32 { self.compute().await } }");
        // A plain `const` item must still parse as a const, not a const fn.
        assert_structural_idempotent("const MAX: i32 = 100;");
    }

    #[test]
    fn async_unsafe_const_and_await_round_trip() {
        assert_structural_idempotent("fn f() { unsafe { raw_call(); } }");
        assert_structural_idempotent("fn f() -> i32 { const { 1 + 2 } }");
        assert_structural_idempotent("fn f() -> T { async { compute() } }");
        assert_structural_idempotent("fn f() -> T { async move { use_it(x) } }");
        assert_structural_idempotent("fn f() -> T { fetch().await }");
        assert_structural_idempotent("fn f() -> T { client.get(url).await?.body().await }");
    }

    #[test]
    fn if_let_and_while_let_round_trip() {
        assert_structural_idempotent("fn f(o: O) { if let Some(x) = o { g(x); } }");
        assert_structural_idempotent("fn f(o: O) -> i32 { if let Some(x) = o { x } else { 0 } }");
        assert_structural_idempotent("fn f(o: O) { while let Some(x) = next() { use_it(x); } }");
        assert_structural_idempotent("fn f(n: N) { if let A(a) = n { g(a); } else if let B(b) = n { h(b); } else { z(); } }");
    }

    #[test]
    fn range_patterns_round_trip() {
        assert_structural_idempotent("fn f(n: i32) -> i32 { match n { 1..=5 => 1, 6..10 => 2, _ => 0 } }");
        assert_structural_idempotent("fn f(c: char) -> i32 { match c { 'a'..='z' => 1, '0'..='9' => 2, _ => 0 } }");
        assert_structural_idempotent("fn f(n: i32) -> i32 { match n { ..=0 => 1, _ => 2 } }");
        assert_structural_idempotent("fn f(n: i32) -> i32 { match n { MIN..=MAX => 1, _ => 0 } }");
    }

    #[test]
    fn match_expressions_round_trip() {
        assert_structural_idempotent("fn f(x: i32) -> i32 { match x { 0 => 1, 1 => 2, _ => 0 } }");
        assert_structural_idempotent("fn f(o: Opt) -> i32 { match o { Some(x) => x, None => 0 } }");
        assert_structural_idempotent("fn f(p: Point) -> i32 { match p { Point { x, y } => x, Point { x, .. } => x } }");
        assert_structural_idempotent("fn f(t: T) { match t { (a, b) => g(a), _ => h() } }");
        assert_structural_idempotent("fn f(n: i32) -> i32 { match n { 1 | 2 | 3 => 1, _ => 0 } }");
        assert_structural_idempotent("fn f(n: i32) -> i32 { match n { x if x > 0 => 1, _ => 0 } }");
        assert_structural_idempotent("fn f(e: E) { match e { E::A => {} E::B(x) => g(x), } }");
    }

    #[test]
    fn for_loops_round_trip() {
        assert_structural_idempotent("fn f(items: V) { for item in items { use_it(item); } }");
        assert_structural_idempotent("fn f(m: M) { for (k, v) in m { g(k, v); } }");
    }

    #[test]
    fn impl_blocks_and_methods_round_trip() {
        assert_structural_idempotent("impl Point { fn new() -> Point { make() } }");
        assert_structural_idempotent("impl Point { fn x(&self) -> i32 { self.x } fn set(&mut self, v: i32) {} }");
        assert_structural_idempotent("impl Display for Point { fn fmt(&self) {} }");
        assert_structural_idempotent("impl<T> Wrapper<T> { fn get(self) -> T { self.value } }");
    }

    #[test]
    fn traits_round_trip() {
        assert_structural_idempotent("trait Shape { fn area(&self) -> i32; fn name(&self) -> i32 { 0 } }");
        assert_structural_idempotent("trait Ordered: Eq + Ord {}");
        assert_structural_idempotent("trait Container<T> where T: Clone { fn first(&self) -> T; }");
    }

    #[test]
    fn self_receiver_forms_round_trip() {
        assert_structural_idempotent("impl S { fn a(self) {} fn b(&self) {} fn c(&mut self) {} fn d(mut self) {} }");
        assert_structural_idempotent("impl S { fn e(&'a self) {} }");
    }

    #[test]
    fn use_and_mod_round_trip() {
        assert_structural_idempotent("use std::collections::HashMap;");
        assert_structural_idempotent("use std::fmt as formatting;");
        assert_structural_idempotent("use std::io::*;");
        assert_structural_idempotent("use std::collections::{HashMap, HashSet};");
        assert_structural_idempotent("mod inner { fn helper() {} const N: i32 = 1; }");
        assert_structural_idempotent("mod external;");
    }
}
