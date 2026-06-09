//! The `ferrugo` command-line tool.
//!
//! ```text
//! ferrugo fmt   <file>...   # reformat (comments preserved), printed to stdout
//! ferrugo check <file>...   # parse and report diagnostics; non-zero exit on errors
//! ferrugo ast   <file>...   # print the parsed AST
//! ```

use std::process::ExitCode;

use ferrugo::common::{Edition, Emitter, HumanEmitter, SourceMap};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (command, files) = match args.split_first() {
        Some((cmd, rest)) => (cmd.as_str(), rest),
        None => {
            usage();
            return ExitCode::SUCCESS;
        }
    };

    match command {
        "fmt" => run(files, format_file),
        "check" => run(files, check_file),
        "ast" => run(files, dump_ast),
        "-h" | "--help" | "help" => {
            usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("ferrugo: unknown command `{other}`\n");
            usage();
            ExitCode::FAILURE
        }
    }
}

fn usage() {
    eprintln!(
        "ferrugo — a from-scratch Rust source toolchain\n\n\
         USAGE:\n    \
         ferrugo <command> <file>...\n\n\
         COMMANDS:\n    \
         fmt      reformat the file(s), preserving comments (to stdout)\n    \
         check    parse and report diagnostics (non-zero exit on errors)\n    \
         ast      print the parsed AST\n"
    );
}

/// Runs `action` over each file, returning failure if any file is missing or any action
/// reports a failure.
fn run(files: &[String], action: impl Fn(&str, &str) -> bool) -> ExitCode {
    if files.is_empty() {
        eprintln!("ferrugo: expected at least one file");
        return ExitCode::FAILURE;
    }
    let mut ok = true;
    for file in files {
        match std::fs::read_to_string(file) {
            Ok(src) => ok &= action(file, &src),
            Err(err) => {
                eprintln!("ferrugo: cannot read `{file}`: {err}");
                ok = false;
            }
        }
    }
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn format_file(name: &str, src: &str) -> bool {
    match ferrugo::reformat(src) {
        Ok(formatted) => {
            print!("{formatted}");
            true
        }
        Err(err) => {
            report(name, src, err.diagnostics());
            false
        }
    }
}

fn check_file(name: &str, src: &str) -> bool {
    let parsed = ferrugo::parse_file_recoverable(src);
    if parsed.has_errors() {
        report(name, src, parsed.diagnostics());
        false
    } else {
        eprintln!("{name}: ok ({} item(s))", parsed.node().items.len());
        true
    }
}

fn dump_ast(name: &str, src: &str) -> bool {
    let parsed = ferrugo::parse_file_recoverable(src);
    println!("// AST of {name}\n{:#?}", parsed.node());
    if parsed.has_errors() {
        report(name, src, parsed.diagnostics());
    }
    !parsed.has_errors()
}

/// Renders diagnostics with `file:line:col` locations via the human emitter.
fn report(name: &str, src: &str, diagnostics: &[ferrugo::common::Diagnostic]) {
    let mut source_map = SourceMap::new();
    // Position space matches the parser's (base 0), so spans resolve correctly.
    let _ = source_map.new_source_file(name.to_owned(), src.to_owned());
    let mut emitter = HumanEmitter::stderr();
    emitter.emit_all(diagnostics, Some(&source_map));
}

// Edition is currently fixed to the default; a `--edition` flag can thread it through.
const _: Edition = Edition::Edition2024;
