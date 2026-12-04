# syntax=docker/dockerfile:1.7
#
# Build from the repository root:
#
#   docker build -t llm-gateway .
#   docker compose up --build
#
# Everything this file copies lives inside that context, so the build needs
# nothing that is not checked in.
#
# Toolchain floor: the locked dependency graph needs Rust >= 1.89 (uuid and the
# icu_* crates), which is above the crate's own rust-version = "1.80". 1.89 is
# the oldest image that builds Cargo.lock unchanged; bump it together with
# dependencies, never below 1.89.
FROM rust:1.89-slim-bookworm AS builder

WORKDIR /build

# Keep the target directory inside the image so no host artefacts leak in.
ENV CARGO_INCREMENTAL=0

# Dependency layer: manifests only, plus a throwaway main, so editing source
# does not invalidate the (slow) dependency compile.
COPY Cargo.toml Cargo.lock ./
# Every `[[bin]]` declared in Cargo.toml needs a stub here, or crate resolution
# fails before the dependency cache is populated. tests/test_packaging.rs keeps
# the two lists in sync.
RUN mkdir -p src/bin \
    && printf '' > src/lib.rs \
    && printf 'fn main() {}\n' > src/bin/llm-gateway.rs \
    && printf 'fn main() {}\n' > src/bin/tenant-tool.rs \
    && printf 'fn main() {}\n' > src/bin/check-compose.rs \
    && cargo build --release --bins \
    && rm -rf src

# Application layer. `touch` makes cargo treat every file as newer than the
# stub build, so the real crate is recompiled here.
COPY src ./src
RUN find src -name '*.rs' -exec touch {} + \
    && cargo build --release --bins

FROM debian:bookworm-slim AS runtime

# curl backs the container healthcheck; ca-certificates is needed for TLS to
# the LLM providers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 gateway \
    && useradd --system --create-home --uid 10001 --gid 10001 gateway

WORKDIR /app

COPY --from=builder /build/target/release/llm-gateway /usr/local/bin/llm-gateway
COPY --from=builder /build/target/release/tenant-tool /usr/local/bin/tenant-tool
# Same catalogue local runs use, so the image is self-contained.
COPY config ./config

USER 10001:10001

ENV GATEWAY_ENVIRONMENT=production \
    GATEWAY_HOST=0.0.0.0 \
    GATEWAY_PORT=8080 \
    GATEWAY_TENANTS_FILE=/app/config/tenants.yaml

EXPOSE 8080

# Start period covers tenant loading plus the first upstream connect.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1

# One process per container; scale horizontally with replicas.
CMD ["llm-gateway"]
