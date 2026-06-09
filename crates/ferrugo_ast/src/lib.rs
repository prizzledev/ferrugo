//! # ferrugo_ast
//!
//! The typed abstract syntax tree for Rust, plus the traversal infrastructure generated
//! over it.
//!
//! All node definitions live in the [`node`] module, which is processed by
//! [`ferrugo_visit_macros::define`] to generate the [`Visit`]/[`VisitMut`] traits, the
//! `VisitWith`/`VisitMutWith` entry traits, free recursion functions, and a
//! [`Spanned`](ferrugo_common::Spanned) impl for every node.
//!
//! ## Conventions
//!
//! * Every node stores a `pub span: Span`. Span equality is constant
//!   (position-insensitive), so `#[derive(PartialEq)]` compares nodes structurally.
//! * Recursive children are `Box`ed; child lists are `Vec`s (this slice; the full AST
//!   moves hot lists to `SmallVec`).
//! * Identifiers, keywords, and literal text are [`Atom`](ferrugo_common::Atom)s — the
//!   AST never stores `String`.
//! * Operator precedence lives only in [`precedence`] and is shared by the parser and
//!   codegen.
//!
//! This is the P1 (vertical-slice) node set: free functions, blocks, `let` bindings, and
//! the core expression grammar. Later phases widen it to the complete Rust grammar.

mod precedence;
pub use precedence::*;

#[ferrugo_visit_macros::define]
mod node {
    use ferrugo_common::{Atom, Span};
    use smallvec::SmallVec;

    // ---- Identifiers and paths -------------------------------------------------------

    /// An identifier such as `foo` or `r#match`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Ident {
        /// The identifier text (without the `r#` prefix), interned.
        pub name: Atom,
        pub span: Span,
        /// Whether the identifier was written as a raw identifier (`r#name`).
        pub is_raw: bool,
    }

    /// A path such as `std::vec::Vec`, `foo`, or the qualified `<T as Trait>::Assoc`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Path {
        pub span: Span,
        pub segments: Vec<PathSegment>,
        /// The qualified self-type of a `<Ty as Trait>::item` path; `None` for an ordinary path.
        pub qself: Option<Box<QSelf>>,
    }

    /// The `<Ty as Trait>` qualifier on a qualified path. `position` is how many leading
    /// [`Path::segments`] belong to the trait (`Trait` in `<T as Trait>::A` → `1`; the bare
    /// `<T>::A` → `0`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct QSelf {
        pub span: Span,
        pub ty: Box<Type>,
        pub position: usize,
    }

    /// One `ident` component of a [`Path`], optionally with generic arguments
    /// (`Vec<T>`, `foo::<T>`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct PathSegment {
        pub span: Span,
        pub ident: Ident,
        pub args: Option<GenericArgs>,
    }

    /// Generic arguments applied to a path segment.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum GenericArgs {
        /// Angle-bracketed arguments `<..>`. `turbofish` records whether they were written
        /// with a leading `::` (as required in expression position).
        Angle { args: Vec<GenericArg>, turbofish: bool },
        /// The `Fn`-trait sugar `(A, B) -> C`.
        Parenthesized { inputs: Vec<Type>, output: Option<Box<Type>> },
    }

    /// A single generic argument.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum GenericArg {
        Type(Type),
        Lifetime(Lifetime),
        /// A const generic argument: a `{ .. }` block or a literal.
        Const(Box<Expr>),
        /// An associated-type binding `Name = Type`, as in `Iterator<Item = i32>`.
        Binding(Ident, Type),
    }

    /// A lifetime such as `'a` or `'static` (the `ident` excludes the leading `'`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Lifetime {
        pub span: Span,
        pub ident: Ident,
    }

    // ---- Literals --------------------------------------------------------------------

    /// A literal, storing its raw source symbol losslessly plus an optional suffix.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Lit {
        pub span: Span,
        pub kind: LitKind,
        /// The raw text of the literal (without surrounding quotes for strings), interned.
        pub symbol: Atom,
        /// A type suffix like the `i32` in `0i32`, if present.
        pub suffix: Option<Atom>,
    }

    /// What flavour of literal a [`Lit`] is.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum LitKind {
        Int,
        Float,
        Str,
        ByteStr,
        CStr,
        Char,
        Byte,
        Bool,
        /// A literal the lexer could not parse.
        Err,
    }

    // ---- Operators -------------------------------------------------------------------

    /// A spanned binary operator.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct BinOp {
        pub node: BinOpKind,
        pub span: Span,
    }

    /// A binary operator kind. Precedence and spelling live in [`crate::precedence`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum BinOpKind {
        Add,
        Sub,
        Mul,
        Div,
        Rem,
        And,
        Or,
        BitXor,
        BitAnd,
        BitOr,
        Shl,
        Shr,
        Eq,
        Lt,
        Le,
        Ne,
        Ge,
        Gt,
    }

    /// A spanned unary operator.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct UnOp {
        pub node: UnOpKind,
        pub span: Span,
    }

    /// A unary operator kind.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum UnOpKind {
        Deref,
        Not,
        Neg,
    }

    /// Whether a range is `..` (half-open) or `..=` (inclusive).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum RangeLimits {
        HalfOpen,
        Closed,
    }

    // ---- Types -----------------------------------------------------------------------

    /// A type expression.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Type {
        pub span: Span,
        pub kind: TypeKind,
    }

    /// The kinds of type.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum TypeKind {
        Path(Path),
        Tuple(Vec<Type>),
        /// A reference `&'a mut T` (lifetime and `mut` optional).
        Ref(Option<Lifetime>, bool, Box<Type>),
        /// A raw pointer `*const T` / `*mut T` (the `bool` is `true` for `mut`).
        Ptr(bool, Box<Type>),
        /// A slice `[T]`.
        Slice(Box<Type>),
        /// An array `[T; N]`.
        Array(Box<Type>, Box<Expr>),
        /// A trait object `dyn Trait + Send`.
        TraitObject(Vec<GenericBound>),
        /// An `impl Trait + Send` type.
        ImplTrait(Vec<GenericBound>),
        /// A bare function pointer `fn(A, B) -> C`, with an optional higher-ranked binder
        /// (`for<'a> fn(&'a u8)`); the [`GenericParam`] list is empty when absent.
        BareFn(Vec<GenericParam>, Vec<Type>, Option<Box<Type>>),
        /// The inferred type `_`.
        Infer,
        /// The never type `!`.
        Never,
        /// A type the parser could not parse.
        Err,
    }

    // ---- Patterns --------------------------------------------------------------------

    /// A pattern.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Pat {
        pub span: Span,
        pub kind: PatKind,
    }

    /// The binding mode of an identifier pattern: `ref`/`mut` prefixes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
    pub struct BindingMode {
        pub by_ref: bool,
        pub mutable: bool,
    }

    /// The kinds of pattern.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum PatKind {
        /// A binding such as `x`, `mut x`, `ref x` (a single-segment path is a binding), with
        /// an optional `@`-subpattern as in `x @ Some(y)`.
        Ident(BindingMode, Ident, Option<Box<Pat>>),
        /// The wildcard pattern `_`.
        Wild,
        /// The rest pattern `..`.
        Rest,
        /// A literal pattern such as `1`, `"s"`, `true`, or `-3`.
        Lit(Box<Expr>),
        /// A path pattern such as `Enum::Variant` or a `const`.
        Path(Path),
        /// A tuple-struct / enum-variant pattern such as `Some(x)` or `Point(a, b)`.
        TupleStruct(Path, Vec<Pat>),
        /// A struct pattern such as `Point { x, y }` (the `bool` is `true` if it ends `..`).
        Struct(Path, Vec<FieldPat>, bool),
        /// A tuple pattern `(a, b)`.
        Tuple(Vec<Pat>),
        /// A slice pattern `[a, b, ..]`.
        Slice(Vec<Pat>),
        /// A range pattern `lo..=hi` / `lo..hi` / `..=hi` (endpoints are literals or paths).
        Range(Option<Box<Expr>>, Option<Box<Expr>>, RangeLimits),
        /// A reference pattern `&pat` / `&mut pat`.
        Ref(bool, Box<Pat>),
        /// An or-pattern `a | b | c`.
        Or(Vec<Pat>),
        /// A pattern the parser could not parse.
        Err,
    }

    /// One field of a struct pattern: `x` (shorthand) or `x: subpattern`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct FieldPat {
        pub span: Span,
        pub ident: Ident,
        pub pat: Box<Pat>,
        pub shorthand: bool,
    }

    // ---- Expressions -----------------------------------------------------------------

    /// An expression.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Expr {
        pub span: Span,
        pub kind: ExprKind,
    }

    /// The kinds of expression.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum ExprKind {
        Lit(Lit),
        Path(Path),
        Binary(BinOp, Box<Expr>, Box<Expr>),
        Unary(UnOp, Box<Expr>),
        /// `&expr` or `&mut expr` (the `bool` is `true` for `mut`).
        Ref(bool, Box<Expr>),
        /// A function call `callee(args)`.
        Call(Box<Expr>, Vec<Expr>),
        /// A method call `receiver.method(args)`.
        MethodCall(Box<Expr>, Ident, Vec<Expr>),
        /// A field access `receiver.field` (the member is an identifier, or a digit string
        /// for tuple fields like `.0`).
        Field(Box<Expr>, Ident),
        /// An index expression `receiver[index]`.
        Index(Box<Expr>, Box<Expr>),
        /// `if cond { .. }` with an optional `else` branch (a block or another `if`).
        If(Box<Expr>, Box<Block>, Option<Box<Expr>>),
        /// `if let pat = scrutinee { .. } else { .. }`.
        IfLet(Box<Pat>, Box<Expr>, Box<Block>, Option<Box<Expr>>),
        /// `while let pat = scrutinee { .. }`.
        WhileLet(Box<Pat>, Box<Expr>, Box<Block>),
        /// A block expression `{ .. }`.
        Block(Box<Block>),
        /// An `unsafe { .. }` block.
        Unsafe(Box<Block>),
        /// A `const { .. }` block.
        ConstBlock(Box<Block>),
        /// An `async { .. }` / `async move { .. }` block (the `bool` is `true` for `move`).
        AsyncBlock(bool, Box<Block>),
        /// An `expr.await`.
        Await(Box<Expr>),
        /// `loop { .. }`.
        Loop(Box<Block>),
        /// `while cond { .. }`.
        While(Box<Expr>, Box<Block>),
        /// `for pat in iter { .. }`.
        ForLoop(Box<Pat>, Box<Expr>, Box<Block>),
        /// `match scrutinee { arms }`.
        Match(Box<Expr>, Vec<Arm>),
        /// `return` with an optional value.
        Return(Option<Box<Expr>>),
        /// `break` with an optional label and value.
        Break(Option<Lifetime>, Option<Box<Expr>>),
        /// `continue` with an optional label.
        Continue(Option<Lifetime>),
        /// A label applied to a loop or block, as in `'outer: loop { .. }`.
        Labeled(Lifetime, Box<Expr>),
        /// An assignment `place = value`.
        Assign(Box<Expr>, Box<Expr>),
        /// A compound assignment `place += value` (the [`BinOp`] is the underlying op).
        AssignOp(BinOp, Box<Expr>, Box<Expr>),
        /// A cast `expr as Type`.
        Cast(Box<Expr>, Box<Type>),
        /// A range `start..end` / `start..=end` (either endpoint may be absent).
        Range(Option<Box<Expr>>, Option<Box<Expr>>, RangeLimits),
        /// A tuple `(a, b, c)` (and the unit value `()`).
        Tuple(Vec<Expr>),
        /// An array literal `[a, b, c]`.
        Array(Vec<Expr>),
        /// An array repeat `[elem; count]`.
        Repeat(Box<Expr>, Box<Expr>),
        /// The try operator `expr?`.
        Try(Box<Expr>),
        /// A closure `|args| body` (optionally `move`).
        Closure(Box<Closure>),
        /// A struct literal `Path { field: value, .., ..base }`.
        Struct(Path, Vec<FieldExpr>, Option<Box<Expr>>),
        /// A macro invocation `path!(..)` / `path![..]` / `path!{..}`.
        MacCall(Box<MacCall>),
        /// A parenthesised expression `( e )`, preserved so round-tripping is faithful.
        Paren(Box<Expr>),
        /// An expression the parser could not parse.
        Err,
    }

    /// A macro invocation. The argument tokens are captured as their raw source text so
    /// they re-emit verbatim (a structured token stream replaces this in a later phase).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct MacCall {
        pub path: Path,
        pub delim: MacDelim,
        /// The raw source text between the delimiters, interned.
        pub tokens: Atom,
    }

    /// The delimiter a macro invocation uses.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum MacDelim {
        Paren,
        Bracket,
        Brace,
    }

    /// One field of a struct literal: `x: value` or the shorthand `x`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct FieldExpr {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub ident: Ident,
        pub expr: Box<Expr>,
        pub shorthand: bool,
    }

    /// A closure expression `move |params| -> ret body`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Closure {
        pub is_move: bool,
        pub inputs: Vec<ClosureParam>,
        pub output: Option<Type>,
        pub body: Box<Expr>,
    }

    /// One parameter of a closure: a pattern with an optional type annotation.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ClosureParam {
        pub span: Span,
        pub pat: Pat,
        pub ty: Option<Type>,
    }

    /// One arm of a `match`: `pat if guard => body`, optionally with outer attributes.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Arm {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub pat: Pat,
        pub guard: Option<Box<Expr>>,
        pub body: Box<Expr>,
    }

    // ---- Statements and blocks -------------------------------------------------------

    /// A braced block `{ .. }`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Block {
        pub span: Span,
        pub stmts: SmallVec<[Stmt; 4]>,
    }

    /// A statement, optionally with outer attributes (`#[cfg(..)] let x = ..;`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Stmt {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub kind: StmtKind,
    }

    /// The kinds of statement.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum StmtKind {
        /// A `let` binding.
        Local(Box<Local>),
        /// An item declared inside a block.
        Item(Box<Item>),
        /// An expression without a trailing semicolon (a block's tail value).
        Expr(Box<Expr>),
        /// An expression terminated by a semicolon.
        Semi(Box<Expr>),
        /// A lone `;`.
        Empty,
    }

    /// A `let pat: ty = init else { .. };` binding.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Local {
        pub span: Span,
        pub pat: Pat,
        pub ty: Option<Type>,
        pub init: Option<Box<Expr>>,
        /// The diverging block of a `let ... else { .. }` binding.
        pub else_block: Option<Box<Block>>,
    }

    // ---- Items -----------------------------------------------------------------------

    /// The root of a parsed source file.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Crate {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub items: Vec<Item>,
    }

    /// A top-level or nested item.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Item {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub vis: Visibility,
        pub kind: ItemKind,
    }

    /// The kinds of item.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum ItemKind {
        Fn(Box<Fn>),
        Struct(Box<StructDef>),
        Enum(Box<EnumDef>),
        TypeAlias(Box<TypeAlias>),
        Const(Box<ConstItem>),
        Static(Box<StaticItem>),
        Use(Box<UseTree>),
        Mod(Box<ModItem>),
        Impl(Box<ImplItem>),
        Trait(Box<TraitItem>),
        /// An `extern "C" { .. }` block of foreign item declarations.
        ForeignMod(Box<ForeignMod>),
        /// An `extern crate name;` / `extern crate name as alias;` declaration.
        ExternCrate(Box<ExternCrate>),
        /// An item-position macro invocation, e.g. `thread_local! { .. }`.
        MacCall(Box<MacCall>),
        /// A `macro_rules! name { .. }` definition.
        MacroDef(Box<MacroDef>),
        /// An item the parser could not parse.
        Err,
    }

    /// A `macro_rules! name { .. }` definition (the body captured as raw text).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct MacroDef {
        pub ident: Ident,
        pub delim: MacDelim,
        pub tokens: Atom,
    }

    /// An `impl` block: inherent (`impl T { .. }`) or trait (`impl Tr for T { .. }`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ImplItem {
        pub is_unsafe: bool,
        pub generics: Generics,
        /// The implemented trait, for a trait impl.
        pub trait_: Option<Type>,
        pub self_ty: Type,
        pub items: Vec<Item>,
    }

    /// A `trait` definition.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct TraitItem {
        pub is_unsafe: bool,
        pub ident: Ident,
        pub generics: Generics,
        /// Supertrait bounds, as in `trait Foo: Bar + Baz`.
        pub bounds: Vec<GenericBound>,
        pub items: Vec<Item>,
    }

    /// An `extern "C" { .. }` block: foreign function and static declarations sharing an ABI.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ForeignMod {
        /// The ABI string, e.g. `Some("C")`; `None` for a bare `extern { .. }`.
        pub abi: Option<Atom>,
        pub items: Vec<Item>,
    }

    /// An `extern crate name;` declaration, optionally renamed with `as`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ExternCrate {
        pub ident: Ident,
        /// The local alias in `extern crate name as alias;`.
        pub rename: Option<Ident>,
    }

    /// A function `fn name(params) -> ret { body }`, free or as a method.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Fn {
        pub is_const: bool,
        pub is_async: bool,
        pub is_unsafe: bool,
        /// The `extern` ABI, if any: `Some("C")` for `extern "C" fn`, `Some("")` for a bare
        /// `extern fn` (implicit ABI), `None` for an ordinary function.
        pub abi: Option<Atom>,
        pub ident: Ident,
        pub generics: Generics,
        /// The `self` receiver, for methods.
        pub receiver: Option<SelfParam>,
        pub inputs: SmallVec<[Param; 2]>,
        pub output: Option<Type>,
        /// `None` for a function with no body (e.g. a trait method declaration).
        pub body: Option<Block>,
    }

    /// A method's `self` receiver: `self`, `mut self`, `&self`, `&mut self`, `&'a self`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct SelfParam {
        pub span: Span,
        /// `Some(lifetime?)` for a by-reference receiver (`&self` / `&'a self`); `None` for
        /// a by-value receiver (`self`).
        pub reference: Option<Option<Lifetime>>,
        pub is_mut: bool,
    }

    /// Generic parameters and an optional where-clause, as on `fn f<T>() where T: Bound`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
    pub struct Generics {
        pub params: Vec<GenericParam>,
        pub where_clause: Option<WhereClause>,
    }

    /// One generic parameter, with its bounds (`T: A + B`, `'a: 'b`, `const N: usize`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct GenericParam {
        pub span: Span,
        pub kind: GenericParamKind,
        pub bounds: Vec<GenericBound>,
    }

    /// The flavour of a [`GenericParam`].
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum GenericParamKind {
        Lifetime(Lifetime),
        Type(Ident),
        Const(Ident, Type),
    }

    /// A bound such as `Display`, `?Sized`, `for<'a> Fn(&'a u8)`, or `'a`. The `bool` on a
    /// trait bound is `true` for a relaxed `?Trait` bound; the [`GenericParam`] list is the
    /// optional higher-ranked binder (`for<'a>`), empty when absent.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum GenericBound {
        Trait(bool, Vec<GenericParam>, Path),
        Outlives(Lifetime),
    }

    /// A `where` clause.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct WhereClause {
        pub span: Span,
        pub predicates: Vec<WherePredicate>,
    }

    /// One predicate of a where-clause (`T: Bound` or `'a: 'b`).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct WherePredicate {
        pub span: Span,
        pub bounded: WhereBounded,
        pub bounds: Vec<GenericBound>,
    }

    /// What a [`WherePredicate`] constrains.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum WhereBounded {
        Type(Type),
        Lifetime(Lifetime),
    }

    /// A `struct` definition.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct StructDef {
        pub ident: Ident,
        pub generics: Generics,
        pub body: VariantData,
    }

    /// The body shared by structs and enum variants: named fields, tuple fields, or unit.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum VariantData {
        /// `{ a: A, b: B }`
        Named(Vec<FieldDef>),
        /// `(A, B)`
        Tuple(Vec<FieldDef>),
        /// no body
        Unit,
    }

    /// A field of a struct or enum variant. Tuple fields have no `ident`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct FieldDef {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub vis: Visibility,
        pub ident: Option<Ident>,
        pub ty: Type,
    }

    /// An `enum` definition.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct EnumDef {
        pub ident: Ident,
        pub generics: Generics,
        pub variants: Vec<Variant>,
    }

    /// One variant of an `enum`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Variant {
        pub span: Span,
        pub attrs: Vec<Attribute>,
        pub ident: Ident,
        pub body: VariantData,
        /// An explicit discriminant, as in `Variant = 1`.
        pub disc: Option<Box<Expr>>,
    }

    /// A `type Name = Ty;` alias.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct TypeAlias {
        pub ident: Ident,
        pub generics: Generics,
        pub ty: Option<Type>,
    }

    /// A `const NAME: Ty = expr;` item.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ConstItem {
        pub ident: Ident,
        pub ty: Type,
        pub expr: Option<Box<Expr>>,
    }

    /// A `static NAME: Ty = expr;` item.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct StaticItem {
        pub ident: Ident,
        pub is_mut: bool,
        pub ty: Type,
        pub expr: Option<Box<Expr>>,
    }

    /// A `mod name { .. }` or external `mod name;` module.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ModItem {
        pub ident: Ident,
        /// `None` for an external module declaration `mod name;`.
        pub items: Option<Vec<Item>>,
    }

    /// A `use` tree such as `a::b::{c, d as e, *}`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct UseTree {
        pub span: Span,
        pub prefix: Path,
        pub kind: UseTreeKind,
    }

    /// What a [`UseTree`] does after its prefix path.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum UseTreeKind {
        /// `use a::b;` or `use a::b as c;`
        Simple(Option<Ident>),
        /// `use a::*;`
        Glob,
        /// `use a::{b, c};`
        Nested(Vec<UseTree>),
    }

    /// One parameter of a function, `pat: ty`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Param {
        pub span: Span,
        pub pat: Pat,
        pub ty: Type,
    }

    // ---- Attributes and visibility ---------------------------------------------------

    /// An attribute `#[path args]` / `#![path args]`. `args` is the raw source after the
    /// path up to the closing `]` (e.g. `(Clone)` or ` = "doc"`), captured losslessly.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Attribute {
        pub span: Span,
        pub style: AttrStyle,
        pub path: Path,
        pub args: Option<Atom>,
    }

    /// Whether an attribute is outer (`#[..]`) or inner (`#![..]`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum AttrStyle {
        Outer,
        Inner,
    }

    /// An item's visibility.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Visibility {
        pub span: Span,
        pub kind: VisibilityKind,
    }

    /// The kinds of visibility this slice supports.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum VisibilityKind {
        /// No `pub` — private to the current module.
        Inherited,
        /// `pub`.
        Public,
    }
}

pub use node::*;

pub mod visit {
    //! The traversal traits, namespaced for the `ferrugo_ast::visit::*` import path.
    //!
    //! Re-exports of the [`Visit`](crate::Visit)/[`VisitMut`](crate::VisitMut) traits and
    //! their entry traits. The per-node free `visit_*` functions live at the crate root.
    pub use crate::node::{Fold, FoldWith, Visit, VisitMut, VisitMutWith, VisitWith};
}

// ---- Ergonomic constructors ----------------------------------------------------------

use ferrugo_common::{Atom, DUMMY_SP, Span};

impl Ident {
    /// Creates an identifier.
    #[must_use]
    pub fn new(name: Atom, span: Span) -> Ident {
        Ident { name, span, is_raw: false }
    }

    /// Creates an identifier from a string slice.
    #[must_use]
    pub fn from_str(name: &str, span: Span) -> Ident {
        Ident::new(Atom::new(name), span)
    }
}

impl Path {
    /// A single-segment path from one identifier.
    #[must_use]
    pub fn from_ident(ident: Ident) -> Path {
        Path {
            span: ident.span,
            segments: vec![PathSegment { span: ident.span, ident, args: None }],
            qself: None,
        }
    }

    /// If this path is a single identifier (and not qualified), returns it.
    #[must_use]
    pub fn as_ident(&self) -> Option<&Ident> {
        match self.segments.as_slice() {
            [only] if self.qself.is_none() => Some(&only.ident),
            _ => None,
        }
    }
}

impl Expr {
    /// Wraps an [`ExprKind`] into a spanned expression.
    #[must_use]
    pub fn new(kind: ExprKind, span: Span) -> Expr {
        Expr { span, kind }
    }
}

impl Default for Visibility {
    fn default() -> Visibility {
        Visibility { span: DUMMY_SP, kind: VisibilityKind::Inherited }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrugo_common::{Atom, BytePos, Span, Spanned};

    fn sp(lo: u32, hi: u32) -> Span {
        Span::new(BytePos(lo), BytePos(hi))
    }

    fn ident(name: &str) -> Ident {
        Ident::from_str(name, sp(0, 0))
    }

    fn call(callee: &str, args: Vec<Expr>) -> Expr {
        let path = Expr::new(ExprKind::Path(Path::from_ident(ident(callee))), sp(0, 0));
        Expr::new(ExprKind::Call(Box::new(path), args), sp(0, 0))
    }

    /// `add(1) + add(2)` as an AST, exercising nested traversal.
    fn sample() -> Expr {
        let lit = |s: &str| Expr::new(ExprKind::Lit(Lit { span: sp(0, 0), kind: LitKind::Int, symbol: Atom::new(s), suffix: None }), sp(0, 0));
        let lhs = call("add", vec![lit("1")]);
        let rhs = call("add", vec![lit("2")]);
        Expr::new(ExprKind::Binary(BinOp { node: BinOpKind::Add, span: sp(0, 0) }, Box::new(lhs), Box::new(rhs)), sp(0, 0))
    }

    #[test]
    fn spanned_impl_is_generated() {
        assert!(ident("x").span().exact_eq(sp(0, 0)));
        let p = Path::from_ident(ident("y"));
        // Path also gets a generated Spanned impl.
        let _: Span = p.span();
    }

    #[test]
    fn visit_counts_every_ident() {
        struct Counter {
            idents: usize,
        }
        impl Visit for Counter {
            fn visit_ident(&mut self, _n: &Ident) {
                self.idents += 1;
            }
        }
        let mut c = Counter { idents: 0 };
        sample().visit_with(&mut c);
        // Two `add` calls => two path idents.
        assert_eq!(c.idents, 2);
    }

    #[test]
    fn visit_mut_renames_idents() {
        struct Rename;
        impl VisitMut for Rename {
            fn visit_mut_ident(&mut self, n: &mut Ident) {
                if n.name == "add" {
                    n.name = Atom::new("sum");
                }
            }
        }
        let mut expr = sample();
        expr.visit_mut_with(&mut Rename);

        struct Collect {
            names: Vec<String>,
        }
        impl Visit for Collect {
            fn visit_ident(&mut self, n: &Ident) {
                self.names.push(n.name.as_str().to_owned());
            }
        }
        let mut collect = Collect { names: Vec::new() };
        expr.visit_with(&mut collect);
        assert_eq!(collect.names, vec!["sum".to_owned(), "sum".to_owned()]);
    }

    #[test]
    fn fold_consumes_and_rebuilds() {
        struct Rename;
        impl Fold for Rename {
            fn fold_ident(&mut self, mut n: Ident) -> Ident {
                if n.name == "add" {
                    n.name = Atom::new("sum");
                }
                n
            }
        }
        // Fold consumes the tree and returns a rebuilt one.
        let folded = sample().fold_with(&mut Rename);

        struct Collect {
            names: Vec<String>,
        }
        impl Visit for Collect {
            fn visit_ident(&mut self, n: &Ident) {
                self.names.push(n.name.as_str().to_owned());
            }
        }
        let mut collect = Collect { names: Vec::new() };
        folded.visit_with(&mut collect);
        assert_eq!(collect.names, vec!["sum".to_owned(), "sum".to_owned()]);
    }
}
