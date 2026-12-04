//! Packaging contracts: the Docker image, compose file and settings loader all
//! have to agree, and drift here only shows up at deploy time. These checks are
//! cheap and run with the normal test suite.
//!
//! The heavy lifting lives in [`llm_gateway::compose_check`], so
//! `cargo run --bin check-compose` and `cargo test` validate the same rules.
use std::collections::BTreeSet;

const COMPOSE: &str = include_str!("../docker-compose.yml");
const DOCKERFILE: &str = include_str!("../Dockerfile");

/// Every `KEY:` under the compose `x-gateway-env` anchor.
fn compose_env_names() -> BTreeSet<String> {
    let anchor = COMPOSE
        .split("services:")
        .next()
        .expect("compose file has a services section");
    anchor
        .lines()
        .filter_map(|line| {
            // Entries look like `  GATEWAY_NAME: value`; the section header and
            // comments never start with `GATEWAY_`.
            let (name, _) = line.trim().split_once(':')?;
            let name = name.trim();
            name.starts_with("GATEWAY_").then(|| name.to_string())
        })
        .collect()
}

#[test]
fn compose_gateway_vars_are_all_read_by_settings() {
    let compose = compose_env_names();
    assert!(
        compose.len() > 15,
        "expected a populated env anchor, found {compose:?}"
    );
    let known = llm_gateway::compose_check::settings_env_names();

    let unknown: Vec<_> = compose.difference(&known).cloned().collect();
    assert!(
        unknown.is_empty(),
        "docker-compose.yml passes GATEWAY_* variables the Rust settings loader ignores: {unknown:?}"
    );

    // A typo in either place shows up here rather than as a silently ignored
    // setting in a running container.
    for name in &compose {
        assert!(
            known.contains(name),
            "{name} is not a recognised setting name"
        );
    }
}

#[test]
fn compose_file_resolves_and_matches_the_dockerfile() {
    // The same validation the `check-compose` binary performs: YAML parses,
    // every `${VAR:?...}` resolves, the Dockerfile exists in the build context,
    // every COPY source is present, and the tenants file is copied in.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    match llm_gateway::compose_check::check(root) {
        Ok(report) => {
            assert_eq!(report.services, vec!["gateway", "redis"]);
            assert!(
                report.gateway_vars >= 30,
                "gateway env anchor looks truncated: {} vars",
                report.gateway_vars
            );
            assert_eq!(report.build_context, root);
        }
        Err(problems) => panic!("compose check failed: {problems:#?}"),
    }
}

#[test]
fn compose_build_context_is_the_crate_root() {
    assert!(
        COMPOSE.contains("context: ."),
        "compose must build from the repository root so COPY paths resolve"
    );
    assert!(COMPOSE.contains("dockerfile: Dockerfile"));
}

#[test]
fn dockerfile_toolchain_satisfies_locked_dependencies() {
    let builder = DOCKERFILE
        .lines()
        .find(|line| line.starts_with("FROM rust:"))
        .expect("a rust builder stage");
    let tag = builder
        .trim_start_matches("FROM rust:")
        .split_whitespace()
        .next()
        .expect("image tag");
    let version = tag.split('-').next().expect("version prefix");
    let mut parts = version.split('.');
    let major: u32 = parts.next().and_then(|v| v.parse().ok()).expect("major");
    let minor: u32 = parts.next().and_then(|v| v.parse().ok()).expect("minor");
    // Locked dependencies (uuid, icu_*) need Rust >= 1.89.
    assert!(
        (major, minor) >= (1, 89),
        "builder image rust:{tag} is older than the locked MSRV 1.89"
    );
}

#[test]
fn dockerfile_copies_config_inside_the_build_context() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let tenants = manifest.join("config/tenants.yaml");
    assert!(
        tenants.is_file(),
        "config/tenants.yaml must exist: the image copies it from the build context"
    );

    // The default tenants file the binary looks for must be the one copied in.
    assert!(DOCKERFILE.contains("COPY config ./config"));
    assert!(DOCKERFILE.contains("GATEWAY_TENANTS_FILE=/app/config/tenants.yaml"));

    // There is exactly one catalogue: no second copy to drift out of sync.
    let mut found = 0;
    let mut stack = vec![manifest.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("readable directory") {
            let path = entry.expect("directory entry").path();
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            if path.is_dir() && name != "target" && !name.starts_with('.') {
                stack.push(path);
            } else if name == "tenants.yaml" {
                found += 1;
            }
        }
    }
    assert_eq!(found, 1, "expected exactly one tenants.yaml, found {found}");
}

#[test]
fn ci_workflow_runs_the_rust_pipeline() {
    const CI: &str = include_str!("../.github/workflows/ci.yml");

    let workflow: serde_yaml::Value = serde_yaml::from_str(CI).expect("ci.yml must be valid YAML");
    let jobs = workflow
        .get("jobs")
        .and_then(|jobs| jobs.as_mapping())
        .expect("ci.yml declares jobs");

    let test_job = jobs
        .get(serde_yaml::Value::from("test"))
        .expect("a `test` job");
    let steps = test_job
        .get("steps")
        .and_then(|steps| steps.as_sequence())
        .expect("test job has steps");

    let mut commands: Vec<String> = Vec::new();
    for step in steps {
        if let Some(run) = step.get("run").and_then(|run| run.as_str()) {
            commands.push(run.to_string());
        }
    }
    let script = commands.join("\n");

    for required in [
        "cargo fmt --all -- --check",
        "cargo clippy --all-targets -- -D warnings",
        "cargo test",
        "cargo run --bin check-compose",
    ] {
        assert!(script.contains(required), "CI never runs `{required}`");
    }

    // The container job builds the image from the root context and probes it.
    let container = jobs
        .get(serde_yaml::Value::from("container"))
        .expect("a `container` job");
    let container_script = container
        .get("steps")
        .and_then(|steps| steps.as_sequence())
        .map(|steps| {
            steps
                .iter()
                .filter_map(|step| step.get("run").and_then(|run| run.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    assert!(container_script.contains("docker build -t llm-gateway:ci ."));
    assert!(container_script.contains("/healthz"));
}

#[test]
fn env_example_only_documents_settings_the_loader_reads() {
    const EXAMPLE: &str = include_str!("../.env.example");
    let known = llm_gateway::compose_check::settings_env_names();

    let mut documented: Vec<String> = Vec::new();
    for line in EXAMPLE.lines() {
        let line = line.trim().trim_start_matches('#').trim();
        let Some((name, _)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim();
        if name.starts_with("GATEWAY_") {
            documented.push(name.to_string());
        }
    }
    assert!(
        documented.len() > 30,
        "expected a full example file, found {} GATEWAY_* names",
        documented.len()
    );

    let unknown: Vec<_> = documented
        .iter()
        .filter(|name| !known.contains(*name))
        .cloned()
        .collect();
    assert!(
        unknown.is_empty(),
        ".env.example documents settings the loader ignores: {unknown:?}"
    );
}

#[test]
fn dockerfile_stubs_every_declared_binary() {
    const CARGO: &str = include_str!("../Cargo.toml");

    // Declared `[[bin]]` targets, in order.
    let mut declared: Vec<String> = Vec::new();
    for block in CARGO.split("[[bin]]").skip(1) {
        let name = block
            .lines()
            .find_map(|line| line.trim().strip_prefix("name = "))
            .expect("[[bin]] has a name")
            .trim()
            .trim_matches('"')
            .to_string();
        declared.push(name);
    }
    assert!(declared.len() >= 2, "expected binaries, found {declared:?}");

    // The dependency-caching layer in the Dockerfile must stub each of them, or
    // `cargo build --bins` fails on target resolution before caching anything.
    for name in &declared {
        let stub = format!("src/bin/{name}.rs");
        assert!(
            DOCKERFILE.contains(&stub),
            "Dockerfile dependency layer never creates {stub}; add a stub for `{name}`"
        );
    }

    // And the names must be reachable in `src/bin/` for the real build.
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in &declared {
        assert!(
            manifest.join(format!("src/bin/{name}.rs")).is_file(),
            "Cargo.toml declares bin `{name}` but src/bin/{name}.rs is missing"
        );
    }
}
