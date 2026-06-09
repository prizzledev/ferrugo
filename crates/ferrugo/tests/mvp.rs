//! The P1 vertical-slice acceptance test: the whole pipeline, exercised through the public
//! facade exactly as a downstream consumer would use it.

use ferrugo::prelude::*;

const DEMO: &str = "fn main() {\n    let x = add(1, 2) * 3 - 4;\n    print(x);\n}\nfn add(a: i32, b: i32) -> i32 { a + b }\n";

#[test]
fn parses_without_errors() {
    let parsed = ferrugo::parse_file_recoverable(DEMO);
    assert!(!parsed.has_errors(), "{:#?}", parsed.diagnostics());
    assert_eq!(parsed.node().items.len(), 2);
}

#[test]
fn round_trips_structurally() {
    // parse -> print -> parse preserves the AST, proving the parser and printer agree on
    // precedence and structure (no spurious or missing parentheses).
    ferrugo_testkit::assert_structural_idempotent(DEMO);
}

#[test]
fn visit_mut_rename_pass() {
    struct Rename;
    impl VisitMut for Rename {
        fn visit_mut_ident(&mut self, id: &mut Ident) {
            if id.name == "add" {
                id.name = Atom::new("sum");
            }
        }
    }

    let mut krate = ferrugo::parse_file_recoverable(DEMO).into_node();
    krate.visit_mut_with(&mut Rename);
    let out = ferrugo::to_string(&krate);

    assert!(out.contains("fn sum("), "renamed definition missing:\n{out}");
    assert!(out.contains("sum(1, 2) * 3 - 4"), "renamed call / precedence wrong:\n{out}");
    // The unrelated identifiers are untouched.
    assert!(out.contains("fn main()"), "{out}");
    assert!(out.contains("print(x)"), "{out}");
}

#[test]
fn programmatic_codegen() {
    // Build an expression by hand and print it — the code-generation use case.
    let expr = ferrugo::parse_expr("1 + 2 * 3").expect("parses");
    assert_eq!(ferrugo::to_string(&expr), "1 + 2 * 3");
}

#[test]
fn fold_transform_pass() {
    // The consuming swc-style transform: rewrite every `add` ident to `sum`.
    struct Rename;
    impl Fold for Rename {
        fn fold_ident(&mut self, mut id: Ident) -> Ident {
            if id.name == "add" {
                id.name = Atom::new("sum");
            }
            id
        }
    }

    let krate = ferrugo::parse_file_recoverable(DEMO).into_node();
    let krate = ferrugo::transform(krate, &mut Rename);
    let out = ferrugo::to_string(&krate);
    assert!(out.contains("fn sum("), "{out}");
    assert!(out.contains("sum(1, 2) * 3 - 4"), "{out}");
}
