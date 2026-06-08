//! Thread-safety aliases.
//!
//! By default ferrugo is single-threaded and uses `Rc`/`RefCell` for shared, mutable
//! state — the cheapest option. Enabling the `concurrent` feature swaps in `Arc`/`Mutex`
//! so the same data structures can cross threads. [`Atom`](crate::atom::Atom),
//! [`Span`](crate::span::Span), and [`BytePos`](crate::span::BytePos) are `Send + Sync`
//! either way.

#[cfg(not(feature = "concurrent"))]
mod imp {
    /// Reference-counted shared pointer (`Rc` by default, `Arc` with `concurrent`).
    pub type Lrc<T> = std::rc::Rc<T>;
    /// Shared interior mutability (`RefCell` by default, `Mutex` with `concurrent`).
    pub type Lock<T> = std::cell::RefCell<T>;
}

#[cfg(feature = "concurrent")]
mod imp {
    pub type Lrc<T> = std::sync::Arc<T>;
    pub type Lock<T> = std::sync::Mutex<T>;
}

pub use imp::{Lock, Lrc};
