//! Throughput benchmarks for the lexer, parser, and a full parse→print round trip.
//!
//! Run with `cargo bench -p ferrugo`. Results are reported as bytes/second, which is the
//! natural unit for comparing against other source toolchains (swc reports the same).

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use ferrugo::codegen::{Config, emit_file};
use ferrugo::common::{BytePos, Edition};
use std::hint::black_box;

/// A realistic module using the currently-supported grammar, repeated to form a sizeable
/// input so the measurement is dominated by steady-state throughput rather than setup.
const UNIT: &str = r####"
use std::collections::HashMap;

const LIMIT: i32 = 1024;
static mut COUNTER: i32 = 0;

struct Point { x: i32, y: i32 }

enum Shape { Circle(i32), Rect { w: i32, h: i32 }, Empty }

type Id = i32;

fn distance(a: &Point, b: &Point) -> i32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx * dx + dy * dy
}

fn classify(n: i32) -> i32 {
    if n > LIMIT {
        return n - LIMIT;
    } else if n < 0 {
        -n
    } else {
        n + 1
    }
}

fn run(data: &[i32]) -> i32 {
    let first = data[0];
    let total = compute(first, LIMIT);
    if total > 100 {
        total - 100
    } else {
        total + first
    }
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
