//! Shared test fixtures: isolated app instance + mock upstream.
//!
//! Each test gets its own `AppState`, its own mock upstream on an ephemeral port
//! and its own storage backend, so nothing leaks between tests.
#![allow(dead_code, unused_imports)]
pub mod client;
pub mod embeddings;
pub mod upstream;

pub use client::{
    auth_headers, chat_payload, chat_with, chat_with_user, headers, merge, Client, Resp,
};
pub use embeddings::MockEmbeddings;
pub use llm_gateway::testkit::{
    ACME_KEY as ACME, GLOBEX_KEY as GLOBEX, JUNIOR_KEY as JUNIOR, TINY_KEY as TINY,
};
pub use upstream::{forwarded_messages, MockUpstream};

use llm_gateway::testkit::Harness;
use std::sync::Arc;

/// Everything a test needs: harness handles, mock upstream and a client.
pub struct TestApp {
    pub harness: Harness,
    pub upstream: MockUpstream,
    pub client: Client,
}

impl TestApp {
    pub async fn start() -> Self {
        let upstream = MockUpstream::start().await;
        let harness = Harness::new(&upstream.base_url).await;
        let client = Client::new(harness.router());
        Self {
            harness,
            upstream,
            client,
        }
    }

    pub fn state(&self) -> Arc<llm_gateway::app::AppState> {
        Arc::clone(&self.harness.state)
    }

    /// Rebuild the client (cheap; shares the same state).
    pub fn router(&self) -> axum::Router {
        self.harness.router()
    }
}
