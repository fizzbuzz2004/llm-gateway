//! Provider adapters: canonical OpenAI-shaped request in, normalised response out.
pub mod anthropic;
pub mod base;
pub mod gemini;
pub mod openai;
pub mod registry;

pub use base::{normalise_usage, CanonicalRequest, ProviderError, ProviderResponse, StreamOutcome};
pub use registry::{ProviderRegistry, ProviderRoute};
