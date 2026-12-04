//! `check-compose` — validate `docker-compose.yml` and the `Dockerfile` without
//! a Docker daemon.
//!
//! ```text
//! cargo run --bin check-compose
//! ```
//!
//! Exits non-zero and lists every problem it finds, so it works the same as
//! the `docker compose config` step in CI.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("usage: check-compose [--root <path>]");
                return ExitCode::SUCCESS;
            }
            "--root" => match args.next() {
                Some(path) => root = PathBuf::from(path),
                None => {
                    eprintln!("error: --root needs a path");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("error: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
    }

    match llm_gateway::compose_check::check(&root) {
        Ok(report) => {
            println!(
                "compose file : {}",
                report
                    .compose
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            );
            println!("build context: {}", report.build_context.display());
            println!("services     : {}", report.services.join(", "));
            println!(
                "gateway env  : {} vars ({} GATEWAY_*)",
                report.env_vars, report.gateway_vars
            );
            println!(
                "healthcheck  : {}",
                report.healthcheck.as_deref().unwrap_or("<none>")
            );
            println!("\nconfig OK: parses, interpolates, and matches the settings loader");
            ExitCode::SUCCESS
        }
        Err(problems) => {
            println!(
                "compose file : {}",
                root.join("docker-compose.yml").display()
            );
            println!("\nPROBLEMS");
            for problem in problems {
                println!("  - {problem}");
            }
            ExitCode::FAILURE
        }
    }
}
