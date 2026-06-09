//! `quote!`-style macros that construct the ferrugo AST.
//!
//! Each macro takes a template of Rust source and returns the corresponding AST node, with
//! `#name` holes splicing in the value of `name` (which must be `Into<`the node type`>`):
//!
//! ```ignore
//! use ferrugo_quote::quote_expr;
//! let x = ferrugo::parse_expr("a * b").unwrap();
//! let e = quote_expr!(1 + #x);        // builds the AST of `1 + (a * b)`
//! ```
//!
//! A hole's grammar position follows the macro: expression macros splice `Into<Expr>`,
//! `quote_type!` splices `Into<Type>`, and `quote_pat!` splices `Into<Pat>`. Repetition
//! `#(inner)sep*` splices an iterable of expressions into call/method args, arrays, and tuples
//! (e.g. `quote_expr!([#(#xs),*])` builds an array of the elements of `xs`). The heavy lifting —
//! and the guarantee that no `syn` reaches the runtime path — lives in [`ferrugo_quote_engine`].

use ferrugo_quote_engine::{EntryKind, expand};
use proc_macro::TokenStream;

macro_rules! quote_macro {
    ($(#[$m:meta])* $name:ident => $kind:expr) => {
        $(#[$m])*
        #[proc_macro]
        pub fn $name(input: TokenStream) -> TokenStream {
            expand($kind, input.into()).into()
        }
    };
}

quote_macro!(
    /// Builds an [`Expr`](ferrugo_ast::Expr) from a template, e.g. `quote_expr!(1 + #x)`.
    quote_expr => EntryKind::Expr
);
quote_macro!(
    /// Builds a [`Stmt`](ferrugo_ast::Stmt) from a template, e.g. `quote_stmt!(let y = #x;)`.
    quote_stmt => EntryKind::Stmt
);
quote_macro!(
    /// Builds an [`Item`](ferrugo_ast::Item) from a template, e.g. `quote_item!(fn f() { #body })`.
    quote_item => EntryKind::Item
);
quote_macro!(
    /// Builds a [`Block`](ferrugo_ast::Block) from a template, e.g. `quote_block!({ #stmt })`.
    quote_block => EntryKind::Block
);
quote_macro!(
    /// Builds a [`Type`](ferrugo_ast::Type) from a template, e.g. `quote_type!(Vec<u8>)`.
    quote_type => EntryKind::Type
);
quote_macro!(
    /// Builds a [`Pat`](ferrugo_ast::Pat) from a template, e.g. `quote_pat!(Some(y))`.
    quote_pat => EntryKind::Pat
);
