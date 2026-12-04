//! Packaging check: resolves `docker-compose.yml` the way Compose does and
//! asserts the image build inputs line up with the gateway's settings loader.
//!
//! It lives in the crate rather than in a standalone script so `cargo test` and
//! `cargo clippy` keep it honest. Run it directly with:
//!
//! ```text
//! cargo run --bin check-compose
//! ```
//!
//! The checks mirror `docker compose config` closely enough to catch the
//! failures that only surface at deploy time: YAML that does not parse,
//! duplicate keys (Compose rejects them), unset `${VAR:?…}` variables, a
//! `GATEWAY_*` name the loader ignores, and a `COPY` source that is not in the
//! build context.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;
use regex::Regex;
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::config::Settings;

/// `${NAME}`, `${NAME:-default}` and `${NAME:?message}`.
static INTERP: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([-?])([^}]*))?\}").unwrap());

/// A minimal YAML value with order-independent maps and duplicate-key
/// rejection, which is what Compose itself does.
#[derive(Debug, Clone, PartialEq)]
pub enum Yaml {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Seq(Vec<Yaml>),
    Map(BTreeMap<String, Yaml>),
}

impl Yaml {
    pub fn as_map(&self) -> Option<&BTreeMap<String, Yaml>> {
        match self {
            Yaml::Map(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Yaml::Str(value) => Some(value),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for Yaml {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(YamlVisitor)
    }
}

struct YamlVisitor;

impl<'de> Visitor<'de> for YamlVisitor {
    type Value = Yaml;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a YAML scalar, sequence or mapping")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Yaml, E> {
        Ok(Yaml::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Yaml, E> {
        Ok(Yaml::Int(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Yaml, E> {
        Ok(i64::try_from(value)
            .map(Yaml::Int)
            .unwrap_or(Yaml::Float(value as f64)))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Yaml, E> {
        Ok(Yaml::Float(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Yaml, E> {
        Ok(Yaml::Str(value.to_string()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Yaml, E> {
        Ok(Yaml::Str(value))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Yaml, E> {
        Ok(Yaml::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Yaml, E> {
        Ok(Yaml::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Yaml, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut access: A) -> Result<Yaml, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = access.next_element::<Yaml>()? {
            items.push(item);
        }
        Ok(Yaml::Seq(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Yaml, A::Error> {
        let mut map: BTreeMap<String, Yaml> = BTreeMap::new();
        while let Some((key, value)) = access.next_entry::<Yaml, Yaml>()? {
            let key = match key {
                Yaml::Str(key) => key,
                Yaml::Bool(key) => key.to_string(),
                Yaml::Int(key) => key.to_string(),
                other => {
                    return Err(de::Error::custom(format!(
                        "unsupported mapping key {other:?}"
                    )))
                }
            };
            if map.insert(key.clone(), value).is_some() {
                return Err(de::Error::custom(format!("duplicate key: {key}")));
            }
        }
        Ok(Yaml::Map(map))
    }
}

/// Parse a compose document, rejecting duplicate mapping keys.
pub fn parse(text: &str) -> Result<Yaml, String> {
    serde_yaml::from_str(text).map_err(|error| error.to_string())
}

/// Expand `${VAR}`, `${VAR:-default}` and `${VAR:?message}`.
///
/// Unset `${VAR:?…}` names are collected in `missing` and rendered empty, the
/// way Compose warns about them, so the caller can report every problem at
/// once instead of stopping at the first.
pub fn interpolate<F>(text: &str, environ: F, missing: &mut Vec<String>) -> String
where
    F: Fn(&str) -> Option<String>,
{
    INTERP
        .replace_all(text, |captures: &regex::Captures| {
            let name = &captures[1];
            let op = captures.get(2).map(|m| m.as_str());
            let arg = captures.get(3).map(|m| m.as_str()).unwrap_or("");
            match environ(name) {
                Some(value) if !value.is_empty() => value,
                _ => match op {
                    Some("-") => arg.to_string(),
                    Some("?") => {
                        missing.push(format!("{name}: {arg}"));
                        String::new()
                    }
                    _ => String::new(),
                },
            }
        })
        .into_owned()
}

fn walk<F>(value: Yaml, environ: &F, missing: &mut Vec<String>) -> Yaml
where
    F: Fn(&str) -> Option<String>,
{
    match value {
        Yaml::Str(text) => Yaml::Str(interpolate(&text, environ, missing)),
        Yaml::Seq(items) => Yaml::Seq(
            items
                .into_iter()
                .map(|item| walk(item, environ, missing))
                .collect(),
        ),
        Yaml::Map(map) => Yaml::Map(
            map.into_iter()
                .map(|(key, value)| (key, walk(value, environ, missing)))
                .collect(),
        ),
        other => other,
    }
}

/// Summary of a resolved compose file, printed by the binary on success.
#[derive(Debug, Clone)]
pub struct Report {
    pub compose: PathBuf,
    pub build_context: PathBuf,
    pub services: Vec<String>,
    pub env_vars: usize,
    pub gateway_vars: usize,
    pub healthcheck: Option<String>,
}

/// Every `GATEWAY_*` name `Settings::apply_env` recognises.
pub fn settings_env_names() -> BTreeSet<String> {
    let mut settings = Settings::default();
    let names = std::cell::RefCell::new(BTreeSet::new());
    settings.apply_env(|key| {
        names.borrow_mut().insert(key.to_string());
        None
    });
    names.into_inner()
}

/// Validate `<root>/docker-compose.yml` and the `Dockerfile` it builds.
///
/// Returns every problem found, so one run reports all drift.
pub fn check(root: &Path) -> Result<Report, Vec<String>> {
    check_with_env(root, |name| std::env::var(name).ok())
}

/// Like [`check`], but with an injectable environment (for tests).
pub fn check_with_env<F>(root: &Path, environ: F) -> Result<Report, Vec<String>>
where
    F: Fn(&str) -> Option<String>,
{
    let compose_path = root.join("docker-compose.yml");
    let text = match std::fs::read_to_string(&compose_path) {
        Ok(text) => text,
        Err(error) => {
            return Err(vec![format!(
                "cannot read {}: {error}",
                compose_path.display()
            )])
        }
    };
    let parsed = match parse(&text) {
        Ok(parsed) => parsed,
        Err(error) => return Err(vec![format!("docker-compose.yml does not parse: {error}")]),
    };

    let mut problems: Vec<String> = Vec::new();
    // A sentinel keeps `${GATEWAY_PII_SALT:?...}` from failing the check; the
    // real value only matters inside the container.
    let lookup = |name: &str| {
        if name == "GATEWAY_PII_SALT" {
            return Some("compose-check-salt".to_string());
        }
        environ(name)
    };

    let mut missing = Vec::new();
    let resolved = walk(parsed, &lookup, &mut missing);
    problems.extend(
        missing
            .into_iter()
            .map(|name| format!("missing required variable — {name}")),
    );

    let empty = BTreeMap::new();
    let services = resolved
        .as_map()
        .and_then(|root| root.get("services"))
        .and_then(Yaml::as_map)
        .unwrap_or(&empty);

    if !services.contains_key("gateway") {
        problems.push("no gateway service defined".to_string());
    }
    let gateway = services
        .get("gateway")
        .and_then(Yaml::as_map)
        .unwrap_or(&empty);

    let env = gateway
        .get("environment")
        .and_then(Yaml::as_map)
        .unwrap_or(&empty);
    if gateway.contains_key("environment") && gateway["environment"].as_map().is_none() {
        problems.push("gateway.environment must be a mapping".to_string());
    }

    let known = settings_env_names();
    let gateway_vars: Vec<&String> = env
        .keys()
        .filter(|name| name.starts_with("GATEWAY_"))
        .collect();
    for name in &gateway_vars {
        if !known.contains(*name) {
            problems.push(format!("{name} is not read by Settings::apply_env"));
        }
    }

    let build = gateway
        .get("build")
        .and_then(Yaml::as_map)
        .unwrap_or(&empty);
    let context = normalize(&root.join(build.get("context").and_then(Yaml::as_str).unwrap_or(".")));
    let dockerfile = context.join(
        build
            .get("dockerfile")
            .and_then(Yaml::as_str)
            .unwrap_or("Dockerfile"),
    );
    if !dockerfile.is_file() {
        problems.push(format!("dockerfile not found: {}", dockerfile.display()));
    }

    let copied = if dockerfile.is_file() {
        let text = std::fs::read_to_string(&dockerfile).unwrap_or_default();
        copy_sources(&text, &context, &mut problems)
    } else {
        BTreeSet::new()
    };

    // The tenants file has to arrive in the image through a COPY source.
    let tenants = env
        .get("GATEWAY_TENANTS_FILE")
        .and_then(Yaml::as_str)
        .unwrap_or("");
    let relative = tenants.strip_prefix("/app/").unwrap_or(tenants);
    let covered = copied
        .iter()
        .any(|source| relative == source || relative.starts_with(&format!("{source}/")));
    if !tenants.is_empty() && !covered {
        problems.push(format!(
            "GATEWAY_TENANTS_FILE {tenants} is not copied into the image"
        ));
    }

    if !problems.is_empty() {
        return Err(problems);
    }

    let healthcheck = gateway
        .get("healthcheck")
        .and_then(Yaml::as_map)
        .and_then(|check| check.get("test"))
        .map(|test| match test {
            Yaml::Str(command) => command.clone(),
            Yaml::Seq(items) => items
                .iter()
                .map(|item| match item {
                    Yaml::Str(text) => text.clone(),
                    other => format!("{other:?}"),
                })
                .collect::<Vec<_>>()
                .join(" "),
            other => format!("{other:?}"),
        });

    Ok(Report {
        compose: compose_path,
        build_context: context,
        services: services.keys().cloned().collect(),
        env_vars: env.len(),
        gateway_vars: gateway_vars.len(),
        healthcheck,
    })
}

/// Collapse `.`/`..` segments so prints and error messages stay short.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Collect `COPY` sources, confirming each exists in the build context.
///
/// `COPY --from=…` stages are skipped: they reference the builder image, not
/// the context.
fn copy_sources(text: &str, context: &Path, problems: &mut Vec<String>) -> BTreeSet<String> {
    let mut sources = BTreeSet::new();
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line
            .strip_prefix("COPY ")
            .or_else(|| line.strip_prefix("copy "))
        else {
            continue;
        };
        if rest.contains("--from=") {
            continue;
        }
        let parts: Vec<&str> = rest
            .split_whitespace()
            .filter(|part| !part.starts_with("--"))
            .collect();
        if parts.len() < 2 {
            continue;
        }
        for source in &parts[..parts.len() - 1] {
            sources.insert((*source).to_string());
            if !context.join(source).exists() {
                problems.push(format!("COPY source missing from build context: {source}"));
            }
        }
    }
    sources
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(name: &str) -> Option<String> {
        match name {
            "SET" => Some("value".into()),
            "EMPTY" => Some(String::new()),
            _ => None,
        }
    }

    #[test]
    fn interpolation_matches_compose_rules() {
        let mut missing = Vec::new();
        assert_eq!(
            interpolate(
                "${SET}-${UNSET:-fallback}-${EMPTY:-fallback}",
                env,
                &mut missing
            ),
            "value-fallback-fallback"
        );
        assert!(missing.is_empty());
    }

    #[test]
    fn required_variables_are_reported() {
        let mut missing = Vec::new();
        let rendered = interpolate("${NEEDED:?set it}", env, &mut missing);
        assert_eq!(rendered, "");
        assert_eq!(missing, vec!["NEEDED: set it".to_string()]);
    }

    #[test]
    fn duplicate_keys_are_rejected() {
        let error = parse("services:\n  a:\n    image: x\n    image: y\n").unwrap_err();
        assert!(error.contains("duplicate key"), "{error}");
    }

    #[test]
    fn copy_sources_are_checked_against_the_context() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut problems = Vec::new();
        let sources = copy_sources(
            "COPY Cargo.toml Cargo.lock ./\nCOPY --from=builder /build/x /usr/bin/x\nCOPY config ./config\n",
            root,
            &mut problems,
        );
        assert_eq!(
            sources,
            ["Cargo.toml", "Cargo.lock", "config"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert!(problems.is_empty(), "{problems:?}");
    }
}
