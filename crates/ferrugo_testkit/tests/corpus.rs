//! A real-world corpus harness: parse, print, and re-parse every Rust source file in the
//! ferrugo workspace itself. This validates two production guarantees on actual code:
//!
//! 1. **No panics** — parsing and printing any of these files never panics (the core
//!    contract), even where a construct is not yet supported.
//! 2. **Round-trip stability** — every file that parses cleanly survives
//!    `parse → print → parse` with an identical AST (no precedence drift, no lost nodes).

use std::fs;
use std::path::{Path, PathBuf};

use ferrugo_codegen::{Config, emit_file};
use ferrugo_common::Edition;
use ferrugo_parser::parse_file;

fn workspace_crates_dir() -> PathBuf {
    // CARGO_MANIFEST_DIR = <workspace>/crates/ferrugo_testkit
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().expect("crates dir").to_path_buf()
}

fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            // Skip build artifacts.
            if path.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            collect_rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn ferrugo_parses_and_round_trips_its_own_source() {
    let mut files = Vec::new();
    collect_rust_files(&workspace_crates_dir(), &mut files);
    files.sort();
    assert!(files.len() >= 10, "expected to find the workspace source files, found {}", files.len());

    let mut clean = 0usize;
    let mut round_tripped = 0usize;
    let mut total_bytes = 0usize;
    let mut drift = Vec::new();

    for file in &files {
        let Ok(src) = fs::read_to_string(file) else { continue };
        total_bytes += src.len();

        // Must never panic — these calls are the no-panic contract under test.
        let parsed = parse_file(&src, Edition::Edition2024);
        let printed = emit_file(&parsed.node, &Config::default()).code;
        let reparsed = parse_file(&printed, Edition::Edition2024);

        if !parsed.has_errors() {
            clean += 1;
            if !reparsed.has_errors() && parsed.node == reparsed.node {
                round_tripped += 1;
            } else {
                drift.push(file.clone());
            }
        } else if let Some(first) = parsed.diagnostics.iter().find(|d| d.is_error()) {
            let where_ = first.primary_span().map_or(0, |s| s.lo.0) as usize;
            let from = where_.saturating_sub(40);
            let snippet = src.get(from..src.len().min(where_ + 10)).unwrap_or("");
            eprintln!("  NOT-CLEAN {}: {} @ ...{:?}", file.display(), first.message, snippet);
        }
    }

    eprintln!(
        "corpus: {} files, {} KiB; {}/{} parsed cleanly, {} round-tripped",
        files.len(),
        total_bytes / 1024,
        clean,
        files.len(),
        round_tripped,
    );
    if !drift.is_empty() {
        eprintln!("round-trip drift in:");
        for f in &drift {
            eprintln!("  {}", f.display());
        }
    }

    // Every file that parses cleanly must round-trip without drift.
    assert_eq!(round_tripped, clean, "some cleanly-parsed files did not round-trip");
    // ferrugo's own source spans a wide slice of the grammar; ≥90% should parse cleanly.
    assert!(clean * 10 >= files.len() * 9, "too few files parsed cleanly: {clean}/{}", files.len());
}
