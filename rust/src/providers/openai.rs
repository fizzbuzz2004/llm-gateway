//! OpenAI chat-completions adapter (also serves OpenAI-compatible endpoints).
use super::base::{
    field, normalise_usage, text_field, CanonicalRequest, ProviderAdapter, ProviderError,
    ProviderResponse, StreamOutcome,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub struct OpenAIAdapter {
    base_url: String,
}

impl OpenAIAdapter {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
        }
    }
}

impl ProviderAdapter for OpenAIAdapter {
    fn name(&self) -> &'static str {
        "openai"
    }

    fn endpoint(&self, request: &CanonicalRequest) -> String {
        let (_, model) = CanonicalRequest::split_model(&request.model);
        if model.contains("embedding") {
            return format!("{}/v1/embeddings", self.base_url);
        }
        format!("{}/v1/chat/completions", self.base_url)
    }

    fn build_payload(&self, request: &CanonicalRequest) -> Value {
        let (_, model) = CanonicalRequest::split_model(&request.model);
        let mut payload = request.payload.clone();
        payload.insert("model".into(), Value::String(model.to_string()));
        if request.stream {
            payload.insert("stream".into(), Value::Bool(true));
            // Ask for usage on the final chunk so cost tracking stays exact.
            payload
                .entry("stream_options".to_string())
                .or_insert_with(|| json!({"include_usage": true}));
        }
        Value::Object(payload)
    }

    fn headers(&self, credential: &str, _request: &CanonicalRequest) -> HashMap<String, String> {
        HashMap::from([
            ("Authorization".to_string(), format!("Bearer {credential}")),
            ("Content-Type".to_string(), "application/json".to_string()),
        ])
    }

    fn parse_response(&self, body: &Value, model: &str) -> Result<ProviderResponse, ProviderError> {
        let usage = normalise_usage(body.get("usage"));
        let full_model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(model)
            .to_string();
        Ok(ProviderResponse {
            status_code: 200,
            body: body.clone(),
            usage,
            model: full_model,
            provider: self.name().to_string(),
            headers: HashMap::new(),
        })
    }

    fn parse_stream_event(
        &self,
        _event_name: Option<&str>,
        data: &Map<String, Value>,
        outcome: &mut StreamOutcome,
    ) -> Result<Option<String>, ProviderError> {
        if let Some(error) = data.get("error") {
            let message = error
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("upstream stream error");
            return Err(ProviderError::new(message, None, true));
        }
        if let Some(usage) = data.get("usage") {
            outcome.usage = normalise_usage(Some(usage));
        }
        if let Some(model) = text_field(data, "model") {
            outcome.model = model.to_string();
        }
        let choices = match data.get("choices").and_then(|v| v.as_array()) {
            Some(choices) if !choices.is_empty() => choices,
            _ => return Ok(None),
        };
        let Some(Value::Object(choice)) = choices.first() else {
            return Ok(None);
        };
        if let Some(finish) = text_field(choice, "finish_reason") {
            outcome.finish_reason = Some(finish.to_string());
        }
        let content = field(choice, "delta")
            .and_then(|delta| text_field(delta, "content"))
            .map(str::to_string);
        if let Some(text) = &content {
            outcome.add_text(text);
        }
        Ok(content)
    }
}

/// Azure OpenAI deployment: `api-key` header auth instead of bearer.
pub struct AzureOpenAiAdapter {
    inner: OpenAIAdapter,
}

impl AzureOpenAiAdapter {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            inner: OpenAIAdapter::new(base_url),
        }
    }
}

impl ProviderAdapter for AzureOpenAiAdapter {
    fn name(&self) -> &'static str {
        "azure_openai"
    }

    fn endpoint(&self, request: &CanonicalRequest) -> String {
        self.inner.endpoint(request)
    }

    fn build_payload(&self, request: &CanonicalRequest) -> Value {
        self.inner.build_payload(request)
    }

    fn headers(&self, credential: &str, _request: &CanonicalRequest) -> HashMap<String, String> {
        HashMap::from([
            ("api-key".to_string(), credential.to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
        ])
    }

    fn parse_response(&self, body: &Value, model: &str) -> Result<ProviderResponse, ProviderError> {
        self.inner.parse_response(body, model)
    }

    fn parse_stream_event(
        &self,
        event_name: Option<&str>,
        data: &Map<String, Value>,
        outcome: &mut StreamOutcome,
    ) -> Result<Option<String>, ProviderError> {
        self.inner.parse_stream_event(event_name, data, outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usage::Usage;

    fn request(payload: Value) -> CanonicalRequest {
        CanonicalRequest::new("gpt-4o", payload.as_object().unwrap().clone())
    }

    #[test]
    fn endpoint_and_embedding_route() {
        let adapter = OpenAIAdapter::new("https://api.test/");
        assert_eq!(
            adapter.endpoint(&request(json!({}))),
            "https://api.test/v1/chat/completions"
        );
        let embedding = CanonicalRequest::new("text-embedding-3-small", Map::new());
        assert_eq!(
            adapter.endpoint(&embedding),
            "https://api.test/v1/embeddings"
        );
    }

    #[test]
    fn payload_strips_prefix_and_requests_usage() {
        let adapter = OpenAIAdapter::new("https://api.test");
        let streaming = CanonicalRequest::new(
            "openai/gpt-4o-mini",
            json!({"messages": [], "stream": true})
                .as_object()
                .unwrap()
                .clone(),
        );
        let payload = adapter.build_payload(&streaming);
        assert_eq!(payload["model"], "gpt-4o-mini");
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["stream_options"]["include_usage"], true);
        assert_eq!(
            adapter.headers("sk-1", &streaming)["Authorization"],
            "Bearer sk-1"
        );
    }

    #[test]
    fn parses_non_streaming_response() {
        let adapter = OpenAIAdapter::new("https://api.test");
        let body = json!({
            "id": "x", "model": "gpt-4o-2024",
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        });
        let response = adapter.parse_response(&body, "gpt-4o").unwrap();
        assert_eq!(response.provider, "openai");
        assert_eq!(response.model, "gpt-4o-2024");
        assert_eq!(
            response.usage,
            Usage {
                prompt_tokens: 5,
                completion_tokens: 2,
                cached_tokens: 0
            }
        );
    }

    #[test]
    fn stream_deltas_accumulate_text_and_usage() {
        let adapter = OpenAIAdapter::new("https://api.test");
        let mut outcome = StreamOutcome::new("gpt-4o");
        let chunk = serde_json::json!({
            "choices": [{"delta": {"content": "Hel"}, "finish_reason": null}]
        });
        let delta = adapter
            .parse_stream_event(None, chunk.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(delta.as_deref(), Some("Hel"));
        let second = serde_json::json!({
            "choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]
        });
        adapter
            .parse_stream_event(None, second.as_object().unwrap(), &mut outcome)
            .unwrap();
        let usage = serde_json::json!({"usage": {"prompt_tokens": 1, "completion_tokens": 2}});
        adapter
            .parse_stream_event(None, usage.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(outcome.text(), "Hello");
        assert_eq!(outcome.finish_reason.as_deref(), Some("stop"));
        assert_eq!(outcome.usage.completion_tokens, 2);
    }

    #[test]
    fn stream_error_is_raised() {
        let adapter = OpenAIAdapter::new("https://api.test");
        let mut outcome = StreamOutcome::new("gpt-4o");
        let data = json!({"error": {"message": "boom"}});
        let error = adapter
            .parse_stream_event(None, data.as_object().unwrap(), &mut outcome)
            .unwrap_err();
        assert_eq!(error.message, "boom");
    }
}
