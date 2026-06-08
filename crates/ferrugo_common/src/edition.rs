//! The Rust edition a piece of source is interpreted under.
//!
//! Edition is metadata: the lexer uses it to decide which identifiers are reserved
//! (e.g. `async`/`dyn` in 2018, reserved string prefixes in 2021, `gen` in 2024) and
//! the parser threads it into the produced AST. The AST itself only encodes *structural*
//! edition differences as nodes/fields — never edition validation logic.

use core::fmt;

/// A Rust language edition.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum Edition {
    Edition2015,
    Edition2018,
    Edition2021,
    /// The current default for freshly parsed source.
    #[default]
    Edition2024,
}

impl Edition {
    /// The canonical short name (`"2015"`, `"2018"`, ...).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Edition::Edition2015 => "2015",
            Edition::Edition2018 => "2018",
            Edition::Edition2021 => "2021",
            Edition::Edition2024 => "2024",
        }
    }

    /// Parses an edition from its short name, returning `None` if unrecognised.
    #[must_use]
    pub fn from_name(s: &str) -> Option<Edition> {
        match s {
            "2015" => Some(Edition::Edition2015),
            "2018" => Some(Edition::Edition2018),
            "2021" => Some(Edition::Edition2021),
            "2024" => Some(Edition::Edition2024),
            _ => None,
        }
    }

    /// `true` for edition 2018 and later (where `async`/`await`/`dyn` are keywords).
    #[must_use]
    pub const fn at_least_2018(self) -> bool {
        (self as u8) >= (Edition::Edition2018 as u8)
    }

    /// `true` for edition 2021 and later (reserved string prefixes, disjoint closures).
    #[must_use]
    pub const fn at_least_2021(self) -> bool {
        (self as u8) >= (Edition::Edition2021 as u8)
    }

    /// `true` for edition 2024 and later (`gen` keyword, RPIT capture rules, ...).
    #[must_use]
    pub const fn at_least_2024(self) -> bool {
        (self as u8) >= (Edition::Edition2024 as u8)
    }
}

impl fmt::Display for Edition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when a string does not name a known edition.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnknownEdition;

impl fmt::Display for UnknownEdition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown Rust edition")
    }
}

impl std::error::Error for UnknownEdition {}

impl core::str::FromStr for Edition {
    type Err = UnknownEdition;

    fn from_str(s: &str) -> Result<Edition, UnknownEdition> {
        Edition::from_name(s).ok_or(UnknownEdition)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_through_str() {
        for ed in [Edition::Edition2015, Edition::Edition2018, Edition::Edition2021, Edition::Edition2024] {
            assert_eq!(Edition::from_name(ed.as_str()), Some(ed));
            assert_eq!(ed.as_str().parse::<Edition>(), Ok(ed));
        }
        assert_eq!(Edition::from_name("1999"), None);
        assert!("1999".parse::<Edition>().is_err());
    }

    #[test]
    fn ordering_gates_are_monotonic() {
        assert!(!Edition::Edition2015.at_least_2018());
        assert!(Edition::Edition2018.at_least_2018());
        assert!(Edition::Edition2024.at_least_2021());
        assert!(Edition::Edition2024.at_least_2024());
        assert!(!Edition::Edition2021.at_least_2024());
    }

    #[test]
    fn default_is_2024() {
        assert_eq!(Edition::default(), Edition::Edition2024);
    }
}
