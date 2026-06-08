//! The `#[define]` attribute macro: ferrugo's visitor generator.
//!
//! Applied to an inline module of AST node definitions, it generates three traversal
//! traits over every `struct`/`enum` in that module:
//!
//! * `Visit` — read-only (`&Node`)
//! * `VisitMut` — in-place mutation (`&mut Node`)
//!
//! plus the `VisitWith`/`VisitMutWith` entry traits (`node.visit_with(&mut v)`), free
//! recursion functions (`visit_<node>(v, n)`), and a [`Spanned`] impl for every struct
//! that has a `span` field.
//!
//! This crate is build-time machinery. It parses ferrugo's *own* node module — never
//! user Rust source — so the from-scratch mandate (no `syn` on the runtime path) is
//! preserved; `syn`/`quote` here are analogous to a `derive` macro's dependencies.
//!
//! # How recursion is generated
//!
//! For each field, the generator unwraps `Box`/`Rc`/`Arc`, `Option`, and `Vec` and, if
//! the core type is another node, emits a call to the corresponding `visit_*` *method*
//! on the visitor (so user overrides take effect). Leaf types (`Atom`, `Span`, `bool`,
//! integers, ...) are skipped. Unknown field shapes are simply treated as leaves.
//!
//! [`Spanned`]: ferrugo_common::Spanned

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TS;
use quote::{format_ident, quote};
use std::collections::HashSet;
use syn::{Fields, GenericArgument, Item, ItemEnum, ItemMod, ItemStruct, PathArguments, Type};

/// Generates the `Visit`/`VisitMut` traversal infrastructure for an AST node module.
///
/// See the [crate docs](crate) for details.
#[proc_macro_attribute]
pub fn define(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let module = syn::parse_macro_input!(item as ItemMod);
    match expand(module) {
        Ok(ts) => ts.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand(module: ItemMod) -> syn::Result<TS> {
    let Some((_brace, items)) = &module.content else {
        return Err(syn::Error::new_spanned(
            &module.ident,
            "#[define] must be applied to an inline module (`mod node { .. }`)",
        ));
    };

    // First pass: collect the set of node type names so field recursion can tell a node
    // apart from a leaf.
    let mut node_names: HashSet<String> = HashSet::new();
    for it in items {
        match it {
            Item::Struct(s) => {
                node_names.insert(s.ident.to_string());
            }
            Item::Enum(e) => {
                node_names.insert(e.ident.to_string());
            }
            _ => {}
        }
    }

    let mut visit_methods = Vec::new();
    let mut visit_mut_methods = Vec::new();
    let mut free_fns = Vec::new();
    let mut with_impls = Vec::new();
    let mut spanned_impls = Vec::new();

    for it in items {
        match it {
            Item::Struct(s) => {
                let body_ref = struct_body(s, &node_names, Mode::Ref);
                let body_mut = struct_body(s, &node_names, Mode::Mut);
                emit_node(
                    &s.ident,
                    body_ref,
                    body_mut,
                    &mut visit_methods,
                    &mut visit_mut_methods,
                    &mut free_fns,
                    &mut with_impls,
                );
                if has_span_field(s) {
                    let name = &s.ident;
                    spanned_impls.push(quote! {
                        #[allow(clippy::all)]
                        impl ::ferrugo_common::Spanned for #name {
                            #[inline]
                            fn span(&self) -> ::ferrugo_common::Span { self.span }
                        }
                    });
                }
            }
            Item::Enum(e) => {
                let body_ref = enum_body(e, &node_names, Mode::Ref);
                let body_mut = enum_body(e, &node_names, Mode::Mut);
                emit_node(
                    &e.ident,
                    body_ref,
                    body_mut,
                    &mut visit_methods,
                    &mut visit_mut_methods,
                    &mut free_fns,
                    &mut with_impls,
                );
            }
            _ => {}
        }
    }

    let generated = quote! {
        #[allow(clippy::all, unused)]
        pub trait Visit {
            #(#visit_methods)*
        }

        #[allow(clippy::all, unused)]
        pub trait VisitMut {
            #(#visit_mut_methods)*
        }

        #[allow(clippy::all, unused)]
        pub trait VisitWith<V: Visit + ?Sized> {
            fn visit_with(&self, v: &mut V);
            fn visit_children_with(&self, v: &mut V);
        }

        #[allow(clippy::all, unused)]
        pub trait VisitMutWith<V: VisitMut + ?Sized> {
            fn visit_mut_with(&mut self, v: &mut V);
            fn visit_mut_children_with(&mut self, v: &mut V);
        }

        #(#free_fns)*
        #(#with_impls)*
        #(#spanned_impls)*
    };

    // Re-emit the original module with the generated infrastructure appended.
    let attrs = &module.attrs;
    let vis = &module.vis;
    let ident = &module.ident;
    Ok(quote! {
        #(#attrs)*
        #vis mod #ident {
            #(#items)*
            #generated
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ref,
    Mut,
}

impl Mode {
    fn method(self, snake: &str) -> syn::Ident {
        match self {
            Mode::Ref => format_ident!("visit_{}", snake),
            Mode::Mut => format_ident!("visit_mut_{}", snake),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_node(
    name: &syn::Ident,
    body_ref: TS,
    body_mut: TS,
    visit_methods: &mut Vec<TS>,
    visit_mut_methods: &mut Vec<TS>,
    free_fns: &mut Vec<TS>,
    with_impls: &mut Vec<TS>,
) {
    let snake = to_snake(&name.to_string());
    let visit = format_ident!("visit_{}", snake);
    let visit_mut = format_ident!("visit_mut_{}", snake);

    visit_methods.push(quote! {
        #[allow(clippy::all, unused_variables)]
        #[inline]
        fn #visit(&mut self, node: &#name) { #visit(self, node) }
    });
    visit_mut_methods.push(quote! {
        #[allow(clippy::all, unused_variables)]
        #[inline]
        fn #visit_mut(&mut self, node: &mut #name) { #visit_mut(self, node) }
    });
    free_fns.push(quote! {
        #[allow(clippy::all, unused_variables)]
        pub fn #visit<V: Visit + ?Sized>(v: &mut V, node: &#name) { #body_ref }
        #[allow(clippy::all, unused_variables)]
        pub fn #visit_mut<V: VisitMut + ?Sized>(v: &mut V, node: &mut #name) { #body_mut }
    });
    with_impls.push(quote! {
        #[allow(clippy::all)]
        impl<V: Visit + ?Sized> VisitWith<V> for #name {
            #[inline]
            fn visit_with(&self, v: &mut V) { v.#visit(self) }
            #[inline]
            fn visit_children_with(&self, v: &mut V) { #visit(v, self) }
        }
        #[allow(clippy::all)]
        impl<V: VisitMut + ?Sized> VisitMutWith<V> for #name {
            #[inline]
            fn visit_mut_with(&mut self, v: &mut V) { v.#visit_mut(self) }
            #[inline]
            fn visit_mut_children_with(&mut self, v: &mut V) { #visit_mut(v, self) }
        }
    });
}

fn struct_body(s: &ItemStruct, nodes: &HashSet<String>, mode: Mode) -> TS {
    let mut stmts = Vec::new();
    match &s.fields {
        Fields::Named(named) => {
            for f in &named.named {
                let Some(id) = &f.ident else { continue };
                let place = match mode {
                    Mode::Ref => quote! { &node.#id },
                    Mode::Mut => quote! { &mut node.#id },
                };
                if let Some(code) = visit_field(place, &f.ty, nodes, mode) {
                    stmts.push(code);
                }
            }
        }
        Fields::Unnamed(unnamed) => {
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                let idx = syn::Index::from(i);
                let place = match mode {
                    Mode::Ref => quote! { &node.#idx },
                    Mode::Mut => quote! { &mut node.#idx },
                };
                if let Some(code) = visit_field(place, &f.ty, nodes, mode) {
                    stmts.push(code);
                }
            }
        }
        Fields::Unit => {}
    }
    if stmts.is_empty() {
        quote! { let _ = (v, node); }
    } else {
        quote! { #(#stmts)* }
    }
}

fn enum_body(e: &ItemEnum, nodes: &HashSet<String>, mode: Mode) -> TS {
    let enum_ident = &e.ident;
    let mut arms = Vec::new();
    for variant in &e.variants {
        let vident = &variant.ident;
        match &variant.fields {
            Fields::Unit => arms.push(quote! { #enum_ident::#vident => {} }),
            Fields::Unnamed(unnamed) => {
                let mut pats = Vec::new();
                let mut bodies = Vec::new();
                for (i, f) in unnamed.unnamed.iter().enumerate() {
                    let bind = format_ident!("x{}", i);
                    if let Some(code) = visit_field(quote! { #bind }, &f.ty, nodes, mode) {
                        pats.push(quote! { #bind });
                        bodies.push(code);
                    } else {
                        pats.push(quote! { _ });
                    }
                }
                arms.push(quote! { #enum_ident::#vident( #(#pats),* ) => { #(#bodies)* } });
            }
            Fields::Named(named) => {
                let mut pats = Vec::new();
                let mut bodies = Vec::new();
                for f in &named.named {
                    let Some(id) = &f.ident else { continue };
                    if let Some(code) = visit_field(quote! { #id }, &f.ty, nodes, mode) {
                        pats.push(quote! { #id });
                        bodies.push(code);
                    }
                }
                arms.push(quote! { #enum_ident::#vident { #(#pats,)* .. } => { #(#bodies)* } });
            }
        }
    }
    quote! { match node { #(#arms)* } }
}

/// Emits the code that visits `place` (an expression of type `&Ty`/`&mut Ty`), or
/// `None` if `Ty` ultimately contains no nodes.
fn visit_field(place: TS, ty: &Type, nodes: &HashSet<String>, mode: Mode) -> Option<TS> {
    let Type::Path(tp) = ty else { return None };
    let seg = tp.path.segments.last()?;
    let name = seg.ident.to_string();
    match name.as_str() {
        "Box" | "Rc" | "Arc" => {
            let inner = first_generic_type(seg)?;
            let deref = match mode {
                Mode::Ref => quote! { &**#place },
                Mode::Mut => quote! { &mut **#place },
            };
            visit_field(deref, inner, nodes, mode)
        }
        "Option" => {
            let inner = first_generic_type(seg)?;
            let body = visit_field(quote! { inner }, inner, nodes, mode)?;
            Some(quote! { if let Some(inner) = #place { #body } })
        }
        "Vec" | "ThinVec" | "VecDeque" => {
            let inner = first_generic_type(seg)?;
            let body = visit_field(quote! { elem }, inner, nodes, mode)?;
            Some(quote! { for elem in #place { #body } })
        }
        "SmallVec" => {
            // SmallVec<[T; N]>: the generic argument is an array type.
            let arg = first_generic_type(seg)?;
            let Type::Array(arr) = arg else { return None };
            let body = visit_field(quote! { elem }, &arr.elem, nodes, mode)?;
            Some(quote! { for elem in #place { #body } })
        }
        other if nodes.contains(other) => {
            let method = mode.method(&to_snake(other));
            Some(quote! { v.#method(#place); })
        }
        _ => None,
    }
}

fn first_generic_type(seg: &syn::PathSegment) -> Option<&Type> {
    let PathArguments::AngleBracketed(ab) = &seg.arguments else { return None };
    ab.args.iter().find_map(|a| match a {
        GenericArgument::Type(t) => Some(t),
        _ => None,
    })
}

fn has_span_field(s: &ItemStruct) -> bool {
    matches!(&s.fields, Fields::Named(named)
        if named.named.iter().any(|f| f.ident.as_ref().is_some_and(|id| id == "span")))
}

fn to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (i, c) in s.char_indices() {
        if c.is_ascii_uppercase() {
            if i != 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}
