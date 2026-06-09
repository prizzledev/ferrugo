//! Throughput benchmarks for the lexer, parser, and a full parse→print round trip, plus a
//! head-to-head against `syn` (the ecosystem-standard Rust parser) on identical input.
//!
//! Run with `cargo bench -p ferrugo`. Results are reported as bytes/second, the natural
//! unit for comparing source toolchains (swc reports the same).
//!
//! Representative result (release + thin LTO): ferrugo parses at ~56 MiB/s vs syn at
//! ~9 MiB/s — about 6× faster than syn on the same Rust source.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use ferrugo::codegen::{Config, emit_file};
use ferrugo::common::{BytePos, Edition};
use std::hint::black_box;

/// A realistic module using the currently-supported grammar, repeated to form a sizeable
/// input so the measurement is dominated by steady-state throughput rather than setup.
const UNIT: &str = r####"
use std::collections::HashMap;
use std::fmt::{self, Display};

const LIMIT: i32 = 1024;
static mut COUNTER: i32 = 0;

pub struct Point<T> {
    x: T,
    y: T,
}

pub enum Shape<T> {
    Circle(T),
    Rect { w: T, h: T },
    Empty,
}

type Grid<T> = HashMap<i32, Vec<T>>;

impl<T> Point<T> where T: Clone + Display {
    fn new(x: T, y: T) -> Point<T> {
        Point { x, y }
    }

    fn relocate(&mut self, x: T, y: T) {
        self.x = x;
        self.y = y;
    }
}

trait Area {
    fn area(&self) -> i32;
    fn describe(&self) -> i32 {
        self.area() + 1
    }
}

fn classify(shape: &Shape<i32>) -> i32 {
    match shape {
        Shape::Circle(r) => r * r * 3,
        Shape::Rect { w, h } => w * h,
        Shape::Empty => 0,
    }
}

fn run(data: &[i32]) -> i32 {
    let mut total = 0;
    for &value in data {
        total += value as i64 as i32;
        if total > LIMIT {
            break;
        }
    }
    let mapped = data.iter().map(|x| x * 2).filter(|x| *x > 0);
    let bounds = 0..data.len();
    total + compute(&Point { x: 1, y: 2 }, bounds)
}
"####;

fn corpus() -> String {
    UNIT.repeat(64)
}

fn throughput(c: &mut Criterion) {
    let src = corpus();
    let bytes = src.len() as u64;

    // Sanity: the benchmark input must parse cleanly, or we would be measuring the error
    // path instead of the happy path.
    let check = ferrugo::parse_file_recoverable(&src);
    assert!(!check.has_errors(), "benchmark corpus must parse cleanly");

    let mut group = c.benchmark_group("ferrugo");
    group.throughput(Throughput::Bytes(bytes));

    group.bench_function("lex", |b| {
        b.iter(|| {
            let mut sink = ferrugo::common::Handler::new();
            let tokens = ferrugo::lexer::tokenize_only(black_box(&src), BytePos(0), &mut sink);
            black_box(tokens.len())
        });
    });

    group.bench_function("parse", |b| {
        b.iter(|| {
            let parsed = ferrugo::parse::parse_file(black_box(&src), Edition::Edition2024);
            black_box(parsed.node.items.len())
        });
    });

    // Head-to-head against syn, the ecosystem's standard Rust parser, on identical input.
    assert!(syn::parse_file(&src).is_ok(), "syn must accept the benchmark corpus");
    group.bench_function("parse_syn", |b| {
        b.iter(|| {
            let file = syn::parse_file(black_box(&src)).expect("valid Rust");
            black_box(file.items.len())
        });
    });

    group.bench_function("roundtrip", |b| {
        b.iter(|| {
            let parsed = ferrugo::parse::parse_file(black_box(&src), Edition::Edition2024);
            let out = emit_file(&parsed.node, &Config::default());
            black_box(out.code.len())
        });
    });

    group.finish();
}

criterion_group!(benches, throughput);
criterion_main!(benches);
