//! Exemplar transforms, demonstrating the codemod ergonomics over the generated visitors.

use ferrugo_ast::{AttrStyle, Attribute, Ident, Item};
use ferrugo_common::{Atom, DUMMY_SP};
use ferrugo_visit::{VisitMut, VisitMutWith};

use crate::builders::path;

/// A [`VisitMut`] pass that renames every occurrence of one identifier to another.
#[derive(Debug)]
pub struct RenameIdent {
    from: Atom,
    to: Atom,
}

impl RenameIdent {
    /// Renames `from` to `to`.
    #[must_use]
    pub fn new(from: &str, to: &str) -> RenameIdent {
        RenameIdent { from: Atom::new(from), to: Atom::new(to) }
    }
}

impl VisitMut for RenameIdent {
    fn visit_mut_ident(&mut self, id: &mut Ident) {
        if id.name == self.from {
            id.name = self.to;
        }
    }
}

/// Renames every `from` identifier to `to` within `node`.
pub fn rename_ident<T>(node: &mut T, from: &str, to: &str)
where
    T: VisitMutWith<RenameIdent>,
{
    node.visit_mut_with(&mut RenameIdent::new(from, to));
}

/// Appends `#[derive(Name, ...)]` to an item's attributes.
pub fn add_derive(item: &mut Item, derives: &[&str]) {
    let inner = format!("({})", derives.join(", "));
    item.attrs.push(Attribute {
        span: DUMMY_SP,
        style: AttrStyle::Outer,
        path: path(&["derive"]),
        args: Some(Atom::new(&inner)),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrugo_codegen::{Config, to_string};

    #[test]
    fn rename_ident_pass() {
        let mut expr = crate::builders::call(
            crate::builders::path_expr(&["old"]),
            vec![crate::builders::int(1)],
        );
        expr.visit_mut_with(&mut RenameIdent::new("old", "new"));
        assert_eq!(to_string(&expr, &Config::default()), "new(1)");
    }

    #[test]
    fn add_derive_attaches_attr() {
        let parsed = ferrugo_parser_reparse();
        let mut item = parsed;
        add_derive(&mut item, &["Clone", "Debug"]);
        let out = to_string(&item, &Config::default());
        assert!(out.contains("#[derive(Clone, Debug)]"), "{out}");
    }

    // Build a struct item by hand (utils has no parser dep).
    fn ferrugo_parser_reparse() -> Item {
        use ferrugo_ast::{ItemKind, StructDef, VariantData, Visibility};
        Item {
            span: DUMMY_SP,
            attrs: Vec::new(),
            vis: Visibility::default(),
            kind: ItemKind::Struct(Box::new(StructDef {
                ident: Ident::from_str("Foo", DUMMY_SP),
                generics: ferrugo_ast::Generics::default(),
                body: VariantData::Unit,
            })),
        }
    }
}
