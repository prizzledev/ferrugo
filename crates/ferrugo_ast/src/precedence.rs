//! The operator precedence and fixity tables — the single source of truth shared by the
//! Pratt parser (which uses them to bind operators) and codegen (which uses them to
//! insert the minimum number of parentheses). Keeping them here, and *only* here,
//! prevents the two from ever disagreeing.

use crate::{BinOpKind, Expr, ExprKind, UnOpKind};

/// Associativity of a binary operator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fixity {
    /// `a - b - c` parses as `(a - b) - c`.
    Left,
    /// `a = b = c` parses as `a = (b = c)`.
    Right,
    /// Comparisons do not chain: `a < b < c` is an error.
    None,
}

/// Precedence of an expression that never needs parentheses around it (literals, paths,
/// calls, parenthesised expressions, ...).
pub const PREC_UNAMBIGUOUS: u8 = u8::MAX;

/// Precedence of prefix unary operators (`-`, `!`, `*`). Binds tighter than any binary
/// operator, looser than postfix calls/field access.
pub const PREC_PREFIX: u8 = 130;

/// Precedence of a cast (`x as T`). Binds tighter than `*` but looser than unary operators.
pub const PREC_CAST: u8 = 120;

/// Precedence of a range expression (`a..b`). Looser than every binary operator.
pub const PREC_RANGE: u8 = 20;

/// Precedence of an assignment (`a = b`, `a += b`). The loosest expression form.
pub const PREC_ASSIGN: u8 = 10;

impl BinOpKind {
    /// Binding power: higher numbers bind tighter.
    ///
    /// Values are spaced by ten so that non-binary operators (`as`, ranges, assignment)
    /// can slot between levels without renumbering.
    #[must_use]
    pub const fn precedence(self) -> u8 {
        match self {
            BinOpKind::Mul | BinOpKind::Div | BinOpKind::Rem => 110,
            BinOpKind::Add | BinOpKind::Sub => 100,
            BinOpKind::Shl | BinOpKind::Shr => 90,
            BinOpKind::BitAnd => 80,
            BinOpKind::BitXor => 70,
            BinOpKind::BitOr => 60,
            BinOpKind::Eq | BinOpKind::Ne | BinOpKind::Lt | BinOpKind::Le | BinOpKind::Gt | BinOpKind::Ge => 50,
            BinOpKind::And => 40,
            BinOpKind::Or => 30,
        }
    }

    /// Associativity. Comparisons are non-associative; everything else is left.
    #[must_use]
    pub const fn fixity(self) -> Fixity {
        match self {
            BinOpKind::Eq | BinOpKind::Ne | BinOpKind::Lt | BinOpKind::Le | BinOpKind::Gt | BinOpKind::Ge => {
                Fixity::None
            }
            _ => Fixity::Left,
        }
    }

    /// The source spelling of the operator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            BinOpKind::Add => "+",
            BinOpKind::Sub => "-",
            BinOpKind::Mul => "*",
            BinOpKind::Div => "/",
            BinOpKind::Rem => "%",
            BinOpKind::And => "&&",
            BinOpKind::Or => "||",
            BinOpKind::BitXor => "^",
            BinOpKind::BitAnd => "&",
            BinOpKind::BitOr => "|",
            BinOpKind::Shl => "<<",
            BinOpKind::Shr => ">>",
            BinOpKind::Eq => "==",
            BinOpKind::Lt => "<",
            BinOpKind::Le => "<=",
            BinOpKind::Ne => "!=",
            BinOpKind::Ge => ">=",
            BinOpKind::Gt => ">",
        }
    }
}

impl UnOpKind {
    /// The source spelling of the operator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            UnOpKind::Deref => "*",
            UnOpKind::Not => "!",
            UnOpKind::Neg => "-",
        }
    }
}

/// The precedence of an expression, for deciding when codegen must parenthesise it.
#[must_use]
pub fn expr_precedence(expr: &Expr) -> u8 {
    match &expr.kind {
        ExprKind::Binary(op, _, _) => op.node.precedence(),
        ExprKind::Unary(_, _) | ExprKind::Ref(_, _) => PREC_PREFIX,
        ExprKind::Cast(_, _) => PREC_CAST,
        ExprKind::Range(_, _, _) => PREC_RANGE,
        // Closures and assignment bind the loosest.
        ExprKind::Closure(_) | ExprKind::Assign(_, _) | ExprKind::AssignOp(_, _, _) => PREC_ASSIGN,
        _ => PREC_UNAMBIGUOUS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplicative_binds_tighter_than_additive() {
        assert!(BinOpKind::Mul.precedence() > BinOpKind::Add.precedence());
    }

    #[test]
    fn comparisons_are_non_associative() {
        assert_eq!(BinOpKind::Lt.fixity(), Fixity::None);
        assert_eq!(BinOpKind::Add.fixity(), Fixity::Left);
    }

    #[test]
    fn prefix_binds_tighter_than_any_binary() {
        assert!(PREC_PREFIX > BinOpKind::Mul.precedence());
    }
}
