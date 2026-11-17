#!/usr/bin/env python3
"""Tenant credential helper.

    uv run python scripts/tenant_tool.py keygen
    uv run python scripts/tenant_tool.py hash "sk-tenant-..."

Prints a fresh API key once and the hash to store in ``config/tenants.yaml``.
Plaintext keys are never persisted by the gateway.
"""

from __future__ import annotations

import secrets
import sys

from app.tenants import hash_api_key


def keygen(prefix: str = "gw") -> None:
    raw = f"{prefix}_{secrets.token_urlsafe(32)}"
    print(f"api_key: {raw}")
    print(f"key_hash: {hash_api_key(raw)}")


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in {"-h", "--help"}:
        print(__doc__)
        return 0
    command = argv[1]
    if command == "keygen":
        keygen(argv[2] if len(argv) > 2 else "gw")
    elif command == "hash" and len(argv) > 2:
        print(hash_api_key(argv[2]))
    else:
        print(f"unknown command: {command}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
