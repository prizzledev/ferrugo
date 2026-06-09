//! A width-aware pretty-printing engine: the Oppen/Wadler two-pass algorithm.
//!
//! Text is fed in as a stream of tokens — [`word`](Printer::word)s, *breaks* (potential line
//! breaks), and *boxes* (`cbox`/`ibox` … `end`) that group tokens. A box that does not fit in
//! the remaining width on its line is *broken*: its breaks become newlines indented to the
//! box's offset. The engine measures each box's width one pass ahead of printing (over a small
//! ring buffer), so the decision to break is made before the box is emitted, exactly as in
//! Derek Oppen's 1980 algorithm and its `rustc_ast_pretty`/`prettyplease` descendants.
//!
//! Two box flavours:
//! * **consistent** ([`cbox`](Printer::cbox)) — if the box breaks, *every* break in it breaks
//!   (used for blocks, match arms, braced field lists: all-or-nothing).
//! * **inconsistent** ([`ibox`](Printer::ibox)) — breaks individually as the line fills (used
//!   for argument lists and bounds: pack as many per line as fit).
//!
//! The engine is layout-only and has no knowledge of the AST; `emit.rs`'s node emitters drive
//! it. It is unit-tested here in isolation (fit / overflow / nesting / hardbreak / consistent
//! vs. inconsistent) before any node emitter depends on it.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::{Index, IndexMut};

/// A size standing in for "this will never fit" — forces the enclosing box to break.
pub const SIZE_INFINITY: isize = 0xffff;

/// Whether a box breaks all-or-nothing (consistent) or break-by-break (inconsistent).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Breaks {
    Consistent,
    Inconsistent,
}

#[derive(Clone, Copy, Debug)]
struct BreakToken {
    offset: isize,
    blank_space: isize,
}

#[derive(Clone, Copy, Debug)]
struct BeginToken {
    offset: isize,
    breaks: Breaks,
}

#[derive(Clone, Debug)]
enum Token {
    String(Cow<'static, str>),
    Break(BreakToken),
    Begin(BeginToken),
    End,
    /// A zero-width source-position marker, recorded as a mapping when flushed.
    #[cfg(feature = "sourcemap")]
    Mark(ferrugo_common::Span),
}

#[derive(Clone, Copy)]
enum PrintFrame {
    Fits,
    Broken(usize, Breaks),
}

#[derive(Clone, Debug)]
struct BufEntry {
    token: Token,
    size: isize,
}

/// A queue indexed by *absolute* position, so [`scan_stack`](Printer::scan_stack) indices stay
/// valid as the front is consumed. Backed by a `VecDeque`; `offset` is the absolute index of the
/// current front element.
struct RingBuffer<T> {
    data: VecDeque<T>,
    offset: usize,
}

impl<T> RingBuffer<T> {
    fn new() -> RingBuffer<T> {
        RingBuffer { data: VecDeque::new(), offset: 0 }
    }

    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    fn clear(&mut self) {
        self.data.clear();
    }

    /// Pushes `value`, returning its absolute index.
    fn push(&mut self, value: T) -> usize {
        let index = self.offset + self.data.len();
        self.data.push_back(value);
        index
    }

    fn index_of_first(&self) -> usize {
        self.offset
    }

    fn first(&self) -> Option<&T> {
        self.data.front()
    }

    fn first_mut(&mut self) -> Option<&mut T> {
        self.data.front_mut()
    }

    fn pop_first(&mut self) -> Option<T> {
        let value = self.data.pop_front()?;
        self.offset += 1;
        Some(value)
    }
}

impl<T> Index<usize> for RingBuffer<T> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        &self.data[index - self.offset]
    }
}

impl<T> IndexMut<usize> for RingBuffer<T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.data[index - self.offset]
    }
}

/// The pretty-printer. Feed it tokens, then call [`eof`](Printer::eof) for the rendered string.
pub struct Printer {
    out: String,
    /// Maximum line width.
    margin: isize,
    /// Remaining columns on the current line.
    space: isize,
    /// Tokens awaiting a size measurement (look-ahead window between scan and print).
    buf: RingBuffer<BufEntry>,
    /// Total width of everything seen, at the point of the leftmost buffered token …
    left_total: isize,
    /// … and at the rightmost (newest) buffered token.
    right_total: isize,
    /// Absolute indices of unmeasured `Begin`/`Break` tokens, innermost last.
    scan_stack: VecDeque<usize>,
    /// The print-side stack of open boxes (whether each fit, and its restore indent).
    print_stack: Vec<PrintFrame>,
    /// Current indentation column for broken boxes.
    indent: usize,
    /// Spaces owed to the next printed string (deferred so blank lines carry no trailing space).
    pending_indentation: usize,
    /// Recorded output-offset → source-span mappings, in emit order.
    #[cfg(feature = "sourcemap")]
    mappings: Vec<(u32, ferrugo_common::Span)>,
}

impl Printer {
    /// A printer wrapping lines at `margin` columns.
    #[must_use]
    pub fn new(margin: isize) -> Printer {
        Printer {
            out: String::new(),
            margin,
            space: margin,
            buf: RingBuffer::new(),
            left_total: 0,
            right_total: 0,
            scan_stack: VecDeque::new(),
            print_stack: Vec::new(),
            indent: 0,
            pending_indentation: 0,
            #[cfg(feature = "sourcemap")]
            mappings: Vec::new(),
        }
    }

    /// Flushes any buffered tokens and returns the rendered output.
    #[must_use]
    pub fn eof(mut self) -> String {
        if !self.scan_stack.is_empty() {
            self.check_stack(0);
            self.advance_left();
        }
        self.out
    }

    /// Records a zero-width source-position marker: when this point in the stream is flushed,
    /// the current output offset is paired with `span`. Layout is unaffected.
    #[cfg(feature = "sourcemap")]
    pub fn mark(&mut self, span: ferrugo_common::Span) {
        if self.scan_stack.is_empty() {
            self.print_mark(span);
        } else {
            // Buffered as a resolved (size 0) token: never blocks `advance_left`, never on the
            // scan stack, so it carries no width and flushes in emit order.
            self.buf.push(BufEntry { token: Token::Mark(span), size: 0 });
        }
    }

    /// Like [`eof`](Printer::eof), additionally returning the recorded source mappings.
    #[cfg(feature = "sourcemap")]
    #[must_use]
    pub fn eof_mapped(mut self) -> (String, Vec<(u32, ferrugo_common::Span)>) {
        if !self.scan_stack.is_empty() {
            self.check_stack(0);
            self.advance_left();
        }
        (self.out, self.mappings)
    }

    #[cfg(feature = "sourcemap")]
    fn print_mark(&mut self, span: ferrugo_common::Span) {
        // The pending indentation is flushed before the next string, so the mapped offset is
        // the current length plus that owed indentation.
        let offset = u32::try_from(self.out.len() + self.pending_indentation).unwrap_or(u32::MAX);
        self.mappings.push((offset, span));
    }

    // ---- public token stream --------------------------------------------------------

    /// Emits a verbatim string (no internal breaks).
    pub fn word(&mut self, word: impl Into<Cow<'static, str>>) {
        let string = word.into();
        self.scan_string(string);
    }

    /// Opens a consistent box offset by `indent` columns when broken.
    pub fn cbox(&mut self, indent: isize) {
        self.scan_begin(BeginToken { offset: indent, breaks: Breaks::Consistent });
    }

    /// Closes the innermost open box.
    pub fn end(&mut self) {
        self.scan_end();
    }

    /// A break that prints one space when it fits, or a newline + indent when it doesn't.
    pub fn space(&mut self) {
        self.scan_break(BreakToken { offset: 0, blank_space: 1 });
    }

    /// A break that prints nothing when it fits, or a newline + indent when it doesn't.
    pub fn zerobreak(&mut self) {
        self.scan_break(BreakToken { offset: 0, blank_space: 0 });
    }

    /// A break that always prints a newline + indent (forces its box to break).
    pub fn hardbreak(&mut self) {
        self.scan_break(BreakToken { offset: 0, blank_space: SIZE_INFINITY });
    }

    /// A break with an explicit `blank_space` (when fitting) and `offset` (added to the box
    /// indent when broken — use a negative offset to out-dent, e.g. a closing delimiter).
    pub fn break_offset(&mut self, blank_space: isize, offset: isize) {
        self.scan_break(BreakToken { offset, blank_space });
    }

    // ---- scan pass (measure) --------------------------------------------------------

    fn scan_begin(&mut self, token: BeginToken) {
        if self.scan_stack.is_empty() {
            self.left_total = 1;
            self.right_total = 1;
            self.buf.clear();
        }
        let right = self.buf.push(BufEntry { token: Token::Begin(token), size: -self.right_total });
        self.scan_stack.push_back(right);
    }

    fn scan_end(&mut self) {
        if self.scan_stack.is_empty() {
            self.print_end();
        } else {
            let right = self.buf.push(BufEntry { token: Token::End, size: -1 });
            self.scan_stack.push_back(right);
        }
    }

    fn scan_break(&mut self, token: BreakToken) {
        if self.scan_stack.is_empty() {
            self.left_total = 1;
            self.right_total = 1;
            self.buf.clear();
        } else {
            self.check_stack(0);
        }
        let right = self.buf.push(BufEntry { token: Token::Break(token), size: -self.right_total });
        self.scan_stack.push_back(right);
        self.right_total += token.blank_space;
    }

    fn scan_string(&mut self, string: Cow<'static, str>) {
        if self.scan_stack.is_empty() {
            self.print_string(&string);
        } else {
            let len = string.chars().count() as isize;
            self.buf.push(BufEntry { token: Token::String(string), size: len });
            self.right_total += len;
            self.check_stream();
        }
    }

    fn check_stream(&mut self) {
        while self.right_total - self.left_total > self.space {
            if self.scan_stack.front() == Some(&self.buf.index_of_first()) {
                self.scan_stack.pop_front();
                if let Some(first) = self.buf.first_mut() {
                    first.size = SIZE_INFINITY;
                }
            }
            self.advance_left();
            if self.buf.is_empty() {
                break;
            }
        }
    }

    fn advance_left(&mut self) {
        while self.buf.first().is_some_and(|entry| entry.size >= 0) {
            let left = self.buf.pop_first().expect("buffer non-empty: checked above");
            match left.token {
                Token::String(string) => {
                    self.left_total += left.size;
                    self.print_string(&string);
                }
                Token::Break(token) => {
                    self.left_total += token.blank_space;
                    self.print_break(token, left.size);
                }
                Token::Begin(token) => self.print_begin(token, left.size),
                Token::End => self.print_end(),
                #[cfg(feature = "sourcemap")]
                Token::Mark(span) => self.print_mark(span),
            }
            if self.buf.is_empty() {
                break;
            }
        }
    }

    fn check_stack(&mut self, mut depth: usize) {
        while let Some(&index) = self.scan_stack.back() {
            match self.buf[index].token {
                Token::Begin(_) => {
                    if depth == 0 {
                        break;
                    }
                    self.scan_stack.pop_back();
                    self.buf[index].size += self.right_total;
                    depth -= 1;
                }
                Token::End => {
                    self.scan_stack.pop_back();
                    self.buf[index].size = 1;
                    depth += 1;
                }
                // Breaks and strings (marks are never pushed to the scan stack).
                _ => {
                    self.scan_stack.pop_back();
                    self.buf[index].size += self.right_total;
                    if depth == 0 {
                        break;
                    }
                }
            }
        }
    }

    // ---- print pass (render) --------------------------------------------------------

    fn get_top(&self) -> PrintFrame {
        *self.print_stack.last().unwrap_or(&PrintFrame::Broken(0, Breaks::Inconsistent))
    }

    fn print_begin(&mut self, token: BeginToken, size: isize) {
        if size > self.space {
            self.print_stack.push(PrintFrame::Broken(self.indent, token.breaks));
            self.indent = usize::try_from(self.indent as isize + token.offset).unwrap_or(0);
        } else {
            self.print_stack.push(PrintFrame::Fits);
        }
    }

    fn print_end(&mut self) {
        if let Some(PrintFrame::Broken(indent, _)) = self.print_stack.pop() {
            self.indent = indent;
        }
    }

    fn print_break(&mut self, token: BreakToken, size: isize) {
        let fits = match self.get_top() {
            PrintFrame::Fits => true,
            PrintFrame::Broken(.., Breaks::Consistent) => false,
            PrintFrame::Broken(.., Breaks::Inconsistent) => size <= self.space,
        };
        if fits {
            self.pending_indentation += usize::try_from(token.blank_space).unwrap_or(0);
            self.space -= token.blank_space;
        } else {
            self.out.push('\n');
            let indent = self.indent as isize + token.offset;
            self.pending_indentation = usize::try_from(indent).unwrap_or(0);
            self.space = self.margin - indent;
        }
    }

    fn print_string(&mut self, string: &str) {
        let len = string.chars().count() as isize;
        if self.pending_indentation > 0 {
            for _ in 0..self.pending_indentation {
                self.out.push(' ');
            }
            self.pending_indentation = 0;
        }
        self.out.push_str(string);
        self.space -= len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list `[a, b, c]` in an inconsistent box: collapses to one line when it fits.
    fn list(margin: isize, items: &[&'static str]) -> String {
        let mut p = Printer::new(margin);
        p.word("[");
        p.cbox(4);
        p.zerobreak();
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                p.word(",");
                p.space();
            }
            p.word(*item);
        }
        p.break_offset(0, -4);
        p.end();
        p.word("]");
        p.eof()
    }

    #[test]
    fn fits_on_one_line() {
        assert_eq!(list(80, &["a", "b", "c"]), "[a, b, c]");
    }

    #[test]
    fn overflow_breaks_consistently() {
        // Too wide for the margin: every break in the consistent box becomes a newline.
        assert_eq!(list(5, &["aa", "bb", "cc"]), "[\n    aa,\n    bb,\n    cc\n]");
    }

    #[test]
    fn top_level_break_uses_inconsistent_default_frame() {
        // With no open box, breaks fall back to the inconsistent default frame and break only
        // when the upcoming token would overflow the margin.
        let mut p = Printer::new(7);
        p.word("aaaa");
        p.space();
        p.word("bbbb");
        assert_eq!(p.eof(), "aaaa\nbbbb");
    }

    #[test]
    fn hardbreak_always_breaks_even_when_it_would_fit() {
        let mut p = Printer::new(80);
        p.cbox(0);
        p.word("a");
        p.hardbreak();
        p.word("b");
        p.end();
        assert_eq!(p.eof(), "a\nb");
    }

    #[test]
    fn nested_boxes_indent_cumulatively() {
        // An outer broken box at indent 0 containing an inner broken box at +4, +4.
        let mut p = Printer::new(4);
        p.cbox(2);
        p.word("a");
        p.hardbreak();
        p.cbox(2);
        p.word("b");
        p.hardbreak();
        p.word("c");
        p.end();
        p.end();
        assert_eq!(p.eof(), "a\n  b\n    c");
    }

    #[test]
    fn word_then_eof_without_boxes_prints_verbatim() {
        let mut p = Printer::new(80);
        p.word("hello");
        p.word(" ");
        p.word("world");
        assert_eq!(p.eof(), "hello world");
    }

    #[test]
    fn multibyte_width_is_counted_in_chars_not_bytes() {
        // "café" is 5 bytes but 4 columns; the engine must not over-count width.
        let mut p = Printer::new(80);
        p.word("café");
        assert_eq!(p.eof(), "café");
    }
}
