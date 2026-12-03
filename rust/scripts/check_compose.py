#!/usr/bin/env python3
"""Stand-in for `docker compose config` when no Docker daemon is available.

Resolves the compose file the way Compose does — YAML parse, alias merge,
${VAR:-default} / ${VAR:?error} interpolation — then applies the checks that
actually matter for this stack: duplicate keys, required variables, and that
every GATEWAY_* variable is one the Rust loader reads.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys, like Compose does."""


def _construct_mapping(loader, node, deep=False):
    keys = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in keys:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key: {key!r}", key_node.start_mark
            )
        keys.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)

INTERP = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([-?])([^}]*))?\}")


def interpolate(value: str, environ: dict[str, str], missing: list[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name, op, arg = match.group(1), match.group(2), match.group(3)
        if name in environ and environ[name] != "":
            return environ[name]
        if op == "-":
            return arg or ""
        if op == "?":
            missing.append(f"{name}: {arg}")
            return ""
        return environ.get(name, "")

    return INTERP.sub(replace, value)


def walk(node, environ, missing):
    if isinstance(node, dict):
        return {k: walk(v, environ, missing) for k, v in node.items()}
    if isinstance(node, list):
        return [walk(v, environ, missing) for v in node]
    if isinstance(node, str):
        return interpolate(node, environ, missing)
    return node


def settings_env_names() -> set[str]:
    """Scrape the names passed to apply_env! in src/config.rs."""
    source = (ROOT / "src/config.rs").read_text()
    body = source[source.index("pub fn apply_env") : source.index("fn parse_bool")]
    names = {"GATEWAY_" + n for n in re.findall(r'\b[sobn]!\(\s*\w+,\s*"([A-Z0-9_]+)"', body)}
    names |= set(re.findall(r'get\("(GATEWAY_[A-Z0-9_]+)"\)', body))
    return names


def main() -> int:
    path = ROOT / "docker-compose.yml"
    raw = yaml.load(path.read_text(), Loader=StrictLoader)
    problems: list[str] = []

    environ = dict(os.environ)
    environ.setdefault("GATEWAY_PII_SALT", "compose-check-salt")

    missing: list[str] = []
    resolved = walk(raw, environ, missing)
    problems += [f"missing required variable — {m}" for m in missing]

    services = resolved.get("services") or {}
    if "gateway" not in services:
        problems.append("no gateway service defined")

    gateway = services.get("gateway", {})
    env = gateway.get("environment") or {}
    if not isinstance(env, dict):
        problems.append("gateway.environment must be a mapping")

    known = settings_env_names()
    for name in env:
        if name.startswith("GATEWAY_") and name not in known:
            problems.append(f"{name} is not read by Settings::apply_env")

    build = gateway.get("build") or {}
    context = (ROOT / build.get("context", ".")).resolve()
    dockerfile = context / build.get("dockerfile", "Dockerfile")
    if not dockerfile.is_file():
        problems.append(f"dockerfile not found: {dockerfile}")

    # Every COPY source must exist inside the build context.
    for line in dockerfile.read_text().splitlines():
        match = re.match(r"\s*COPY\s+(.+)$", line)
        if not match or "--from=" in line:
            continue
        parts = match.group(1).split()
        for source in parts[:-1]:
            if not (context / source).exists():
                problems.append(f"COPY source missing from build context: {source}")

    tenants = env.get("GATEWAY_TENANTS_FILE", "")
    container_path = tenants.replace("/app/", "")
    if not (context / container_path).is_file():
        problems.append(f"GATEWAY_TENANTS_FILE {tenants} is not copied into the image")

    print(f"compose file : {path.name}")
    print(f"build context: {context}")
    print(f"services     : {', '.join(services)}")
    print(f"gateway env  : {len(env)} vars ({len([n for n in env if n.startswith('GATEWAY_')])} GATEWAY_*)")
    print(f"healthcheck  : {gateway.get('healthcheck', {}).get('test')}")

    if problems:
        print("\nPROBLEMS")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nconfig OK: parses, interpolates, and matches the settings loader")
    return 0


if __name__ == "__main__":
    sys.exit(main())
