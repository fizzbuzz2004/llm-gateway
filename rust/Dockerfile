# syntax=docker/dockerfile:1.7
# Multi-stage build: compile with the Rust toolchain, ship a minimal runtime.
FROM rust:1.83-slim AS builder

WORKDIR /build

# Dependency layer: manifests only, so source changes do not bust the cache.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src/bin && \
    echo 'fn main() {}' > src/bin/llm-gateway.rs && \
    echo 'fn main() {}' > src/bin/tenant-tool.rs && \
    printf 'pub fn placeholder() {}\n' > src/lib.rs && \
    cargo build --release --bins && \
    rm -rf src

COPY src ./src
# Touch the stubs so cargo recompiles the real sources.
RUN find src -name '*.rs' -exec touch {} + && cargo build --release --bins

FROM debian:bookworm-slim AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --system --create-home --uid 10001 gateway

WORKDIR /app

COPY --from=builder /build/target/release/llm-gateway /usr/local/bin/llm-gateway
COPY --from=builder /build/target/release/tenant-tool /usr/local/bin/tenant-tool
COPY config ./config

USER 10001:10001

ENV GATEWAY_ENVIRONMENT=production \
    GATEWAY_HOST=0.0.0.0 \
    GATEWAY_PORT=8080 \
    GATEWAY_TENANTS_FILE=/app/config/tenants.yaml

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1

# One process per container; scale horizontally with replicas.
CMD ["llm-gateway"]
