//! Packaging contracts: the Docker image, compose file and settings loader all
//! have to agree, and drift here only shows up at deploy time. These checks are
//! cheap and run with the normal test suite.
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

/// Ask the loader which variables it actually reads, without touching the
/// process environment.
fn settings_env_names() -> BTreeSet<String> {
    let mut settings = llm_gateway::config::Settings::default();
    let names = std::cell::RefCell::new(BTreeSet::new());
    settings.apply_env(|key| {
        names.borrow_mut().insert(key.to_string());
        None
    });
    names.into_inner()
}

#[test]
fn compose_gateway_vars_are_all_read_by_settings() {
    let compose = compose_env_names();
    assert!(
        compose.len() > 15,
        "expected a populated env anchor, found {compose:?}"
    );
    let known = settings_env_names();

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
fn compose_build_context_is_the_crate_root() {
    assert!(
        COMPOSE.contains("context: ."),
        "compose must build from rust/ so COPY paths resolve"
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
        "rust/config/tenants.yaml must exist: the image is built from rust/ and \
         cannot reach the repository root"
    );

    // The default tenants file the binary looks for must be the copied one.
    assert!(DOCKERFILE.contains("COPY config ./config"));
    assert!(DOCKERFILE.contains("GATEWAY_TENANTS_FILE=/app/config/tenants.yaml"));

    // Locally, keep the vendored copy in step with the canonical root file.
    let canonical = manifest.join("../config/tenants.yaml");
    if let (Ok(vendored), Ok(root)) = (std::fs::read(&tenants), std::fs::read(&canonical)) {
        assert_eq!(
            vendored, root,
            "rust/config/tenants.yaml has drifted from config/tenants.yaml; recopy it"
        );
    }
}
