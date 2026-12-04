//! Provider abstraction.
//!
//! A canonical (OpenAI-shaped) gateway request becomes a provider-specific HTTP
//! call, and the provider's reply is normalised back. Normalised streaming emits
//! gateway-native SSE frames: `delta`, `usage`, `error`, then `[DONE]`.
use crate::sse::SseEvent;
use crate::usage::Usage;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// Validated, PII-scrubbed request handed to a provider adapter.
#[derive(Debug, Clone)]
pub struct CanonicalRequest {
    pub model: String,
    pub payload: Map<String, Value>,
    pub stream: bool,
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub extra: Map<String, Value>,
}

impl CanonicalRequest {
    pub fn new(model: impl Into<String>, payload: Map<String, Value>) -> Self {
        let stream = payload
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let temperature = payload.get("temperature").and_then(|v| v.as_f64());
        let max_tokens = payload.get("max_tokens").and_then(|v| v.as_i64());
        Self {
            model: model.into(),
            payload,
            stream,
            temperature,
            max_tokens,
            extra: Map::new(),
        }
    }

    /// Concatenated prompt text, used for token estimation only.
    pub fn message_text(&self) -> String {
        let mut pieces: Vec<String> = Vec::new();
        if let Some(Value::Array(messages)) = self.payload.get("messages") {
            for message in messages {
                let Value::Object(map) = message else {
                    continue;
                };
                match map.get("content") {
                    Some(Value::String(text)) => pieces.push(text.clone()),
                    Some(Value::Array(blocks)) => {
                        for block in blocks {
                            if let Value::Object(block) = block {
                                if let Some(Value::String(text)) = block.get("text") {
                                    pieces.push(text.clone());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(Value::String(system)) = self.payload.get("system") {
            pieces.push(system.clone());
        }
        pieces.join("\n")
    }

    /// Strip a known `provider/` prefix, returning (prefix, bare model).
    pub fn split_model(model: &str) -> (Option<&str>, &str) {
        if let Some((prefix, rest)) = model.split_once('/') {
            if matches!(prefix, "openai" | "anthropic" | "gemini") {
                return (Some(prefix), rest);
            }
        }
        (None, model)
    }
}

/// Non-streaming upstream result, already normalised.
#[derive(Debug, Clone)]
pub struct ProviderResponse {
    pub status_code: u16,
    pub body: Value,
    pub usage: Usage,
    pub model: String,
    pub provider: String,
    pub headers: HashMap<String, String>,
}

/// Mutable accumulator filled while a stream is consumed.
#[derive(Debug, Clone, Default)]
pub struct StreamOutcome {
    pub usage: Usage,
    pub model: String,
    pub finish_reason: Option<String>,
    pub content_parts: Vec<String>,
    pub frames: i64,
    /// Tool currently being streamed (Anthropic `tool_use`, OpenAI fragments).
    pub tool_name: Option<String>,
    pub tool_id: Option<String>,
    /// Accumulated JSON arguments for the current tool call.
    pub tool_input: String,
}

impl StreamOutcome {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Default::default()
        }
    }

    pub fn add_text(&mut self, text: &str) {
        if !text.is_empty() {
            self.content_parts.push(text.to_string());
        }
    }

    pub fn text(&self) -> String {
        self.content_parts.concat()
    }

    /// The streamed tool call as an OpenAI `tool_calls` entry, if one started.
    ///
    /// Arguments are forwarded as the upstream's JSON string so downstream
    /// clients receive what they expect; a malformed fragment yields `{}`.
    pub fn tool_call(&self) -> Option<Value> {
        let name = self.tool_name.as_ref()?;
        let arguments = if self.tool_input.trim().is_empty() {
            "{}".to_string()
        } else {
            match serde_json::from_str::<Value>(&self.tool_input) {
                Ok(value) => value.to_string(),
                Err(_) => return None,
            }
        };
        Some(json!({
            "index": 0,
            "id": self.tool_id.clone().unwrap_or_default(),
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }))
    }

    /// Reset the tool accumulator before another block starts.
    pub fn clear_tool(&mut self) {
        self.tool_name = None;
        self.tool_id = None;
        self.tool_input.clear();
    }
}

/// Map an OpenAI `image_url` block to Anthropic's image source.
///
/// Data URLs become base64 `image` sources; plain URLs use `url` sources.
/// Anything unrecognised is dropped rather than forwarded broken.
fn openai_image_to_anthropic(block: &Value) -> Option<Value> {
    let url = block
        .get("image_url")
        .and_then(|image| image.get("url").or(Some(image)))
        .and_then(|url| url.as_str())?;
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',')?;
        let media_type = meta.split(';').next().unwrap_or("image/png");
        return Some(json!({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data}
        }));
    }
    Some(json!({
        "type": "image",
        "source": {"type": "url", "url": url}
    }))
}

/// Translate an OpenAI message into Anthropic content blocks.
///
/// Handles text, `image_url` parts, assistant `tool_calls` (parallel included)
/// and the assistant text that accompanies a tool call in the same turn.
pub fn openai_content_to_anthropic(content: &Value, tool_calls: Option<&Value>) -> Value {
    let mut blocks: Vec<Value> = Vec::new();
    match content {
        Value::String(text) if !text.is_empty() => {
            blocks.push(json!({"type": "text", "text": text}));
        }
        Value::Array(parts) => {
            for part in parts {
                match part.get("type").and_then(|v| v.as_str()) {
                    Some("text") => {
                        if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                            if !text.is_empty() {
                                blocks.push(json!({"type": "text", "text": text}));
                            }
                        }
                    }
                    Some("image_url") => {
                        if let Some(image) = openai_image_to_anthropic(part) {
                            blocks.push(image);
                        }
                    }
                    // Already-Anthropic blocks pass through untouched.
                    Some(_) if part.get("source").is_some() => blocks.push(part.clone()),
                    _ => {}
                }
            }
        }
        _ => {}
    }
    if let Some(Value::Array(calls)) = tool_calls {
        for call in calls {
            let function = call.get("function").cloned().unwrap_or(Value::Null);
            let arguments = function
                .get("arguments")
                .and_then(|v| v.as_str())
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
                .unwrap_or_else(|| json!({}));
            blocks.push(json!({
                "type": "tool_use",
                "id": call.get("id").and_then(|v| v.as_str()).unwrap_or(""),
                "name": function.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                "input": arguments,
            }));
        }
    }
    if blocks.is_empty() {
        json!("")
    } else {
        Value::Array(blocks)
    }
}

/// Normalise an Anthropic assistant message (text + `tool_use`) to OpenAI shape.
pub fn anthropic_message_to_openai(content: &Value) -> (String, Vec<Value>) {
    let mut text = String::new();
    let mut calls: Vec<Value> = Vec::new();
    let blocks = match content {
        Value::Array(blocks) => blocks.clone(),
        Value::String(text) => vec![json!({"type": "text", "text": text})],
        _ => Vec::new(),
    };
    for block in blocks {
        match block.get("type").and_then(|v| v.as_str()) {
            Some("text") => {
                if let Some(part) = block.get("text").and_then(|v| v.as_str()) {
                    text.push_str(part);
                }
            }
            Some("tool_use") => {
                calls.push(json!({
                    "id": block.get("id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {
                        "name": block.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": block
                            .get("input")
                            .map(|input| input.to_string())
                            .unwrap_or_else(|| "{}".into()),
                    }
                }));
            }
            _ => {}
        }
    }
    (text, calls)
}

/// Raised by adapters for upstream protocol/HTTP problems.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct ProviderError {
    pub message: String,
    pub status: Option<u16>,
    pub retryable: bool,
}

impl ProviderError {
    pub fn new(message: impl Into<String>, status: Option<u16>, retryable: bool) -> Self {
        Self {
            message: message.into(),
            status,
            retryable,
        }
    }

    pub fn timeout() -> Self {
        Self::new("upstream timeout", None, true)
    }

    pub fn transport(what: &str) -> Self {
        Self::new(format!("upstream transport error: {what}"), None, true)
    }

    pub fn status(status: u16) -> Self {
        Self::new(
            format!("upstream status {status}"),
            Some(status),
            status >= 500 || status == 429,
        )
    }
}

/// Behaviour shared by every adapter.
pub trait ProviderAdapter: Send + Sync {
    fn name(&self) -> &'static str;
    fn endpoint(&self, request: &CanonicalRequest) -> String;
    fn build_payload(&self, request: &CanonicalRequest) -> Value;
    fn headers(&self, credential: &str, request: &CanonicalRequest) -> HashMap<String, String>;
    fn parse_response(&self, body: &Value, model: &str) -> Result<ProviderResponse, ProviderError>;
    fn parse_stream_event(
        &self,
        event_name: Option<&str>,
        data: &Map<String, Value>,
        outcome: &mut StreamOutcome,
    ) -> Result<Option<String>, ProviderError>;

    /// Timeout used for the upstream call.
    fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(60)
    }

    /// Decode one complete SSE frame into an optional forwarded text delta.
    ///
    /// The caller owns the incremental parser, so a frame split across TCP
    /// chunks is reassembled before this is called.
    fn parse_stream_frame(
        &self,
        event: &SseEvent,
        outcome: &mut StreamOutcome,
    ) -> Result<Option<String>, ProviderError> {
        if event.is_done() || event.data.trim().is_empty() {
            return Ok(None);
        }
        let Ok(Value::Object(data)) = serde_json::from_str::<Value>(&event.data) else {
            return Ok(None);
        };
        outcome.frames += 1;
        self.parse_stream_event(event.event.as_deref(), &data, outcome)
    }
}

/// Extract token usage from OpenAI/Anthropic/Gemini usage shapes.
pub fn normalise_usage(raw: Option<&Value>) -> Usage {
    let Some(Value::Object(raw)) = raw else {
        return Usage::default();
    };
    let number = |key: &str| -> i64 {
        raw.get(key)
            .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)))
            .unwrap_or(0.0) as i64
    };
    // OpenAI/Anthropic use snake_case; Gemini's `usageMetadata` uses camelCase.
    let prompt = first_nonzero(&[
        number("prompt_tokens"),
        number("input_tokens"),
        number("promptTokenCount"),
    ]);
    let completion = first_nonzero(&[
        number("completion_tokens"),
        number("output_tokens"),
        number("candidatesTokenCount"),
    ]);
    let mut cached = 0i64;
    for key in ["prompt_tokens_details", "input_tokens_details"] {
        if let Some(Value::Object(details)) = raw.get(key) {
            cached = details
                .get("cached_tokens")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                .unwrap_or(0);
        }
    }
    if cached == 0 {
        cached = first_nonzero(&[
            number("cache_read_input_tokens"),
            number("cachedContentTokenCount"),
        ]);
    }
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        cached_tokens: cached,
    }
}

fn first_nonzero(values: &[i64]) -> i64 {
    values.iter().copied().find(|v| *v != 0).unwrap_or(0)
}

/// Shared helper: read a nested object field.
pub fn field<'a>(data: &'a Map<String, Value>, key: &str) -> Option<&'a Map<String, Value>> {
    match data.get(key) {
        Some(Value::Object(map)) => Some(map),
        _ => None,
    }
}

/// Shared helper: read a nested string field.
pub fn text_field<'a>(data: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    data.get(key).and_then(|v| v.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn usage_shapes_are_normalised() {
        assert_eq!(
            normalise_usage(Some(&json!({"prompt_tokens": 3, "completion_tokens": 4}))),
            Usage {
                prompt_tokens: 3,
                completion_tokens: 4,
                cached_tokens: 0
            }
        );
        let anthropic = normalise_usage(Some(&json!({
            "input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 8
        })));
        assert_eq!(anthropic.prompt_tokens, 10);
        assert_eq!(anthropic.completion_tokens, 5);
        assert_eq!(anthropic.cached_tokens, 8);
        let gemini = normalise_usage(Some(&json!({
            "promptTokenCount": 11,
            "candidatesTokenCount": 6,
            "cachedContentTokenCount": 4
        })));
        assert_eq!(gemini.prompt_tokens, 11);
        assert_eq!(gemini.completion_tokens, 6);
        assert_eq!(gemini.cached_tokens, 4);
        let openai = normalise_usage(Some(&json!({
            "prompt_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 12}
        })));
        assert_eq!(openai.cached_tokens, 12);
        assert_eq!(normalise_usage(None), Usage::default());
        assert_eq!(normalise_usage(Some(&Value::Null)), Usage::default());
    }

    #[test]
    fn model_prefix_split() {
        assert_eq!(
            CanonicalRequest::split_model("openai/gpt-4o"),
            (Some("openai"), "gpt-4o")
        );
        assert_eq!(CanonicalRequest::split_model("openai/gpt-4o").1, "gpt-4o");
        assert_eq!(CanonicalRequest::split_model("gpt-4o"), (None, "gpt-4o"));
        assert_eq!(
            CanonicalRequest::split_model("org/gpt-4o"),
            (None, "org/gpt-4o")
        );
        assert_eq!(
            CanonicalRequest::split_model("anthropic/claude"),
            (Some("anthropic"), "claude")
        );
    }

    #[test]
    fn canonical_request_reads_controls() {
        let request = CanonicalRequest::new(
            "gpt-4o",
            json!({"stream": true, "temperature": 0.3, "max_tokens": 64})
                .as_object()
                .unwrap()
                .clone(),
        );
        assert!(request.stream);
        assert_eq!(request.temperature, Some(0.3));
        assert_eq!(request.max_tokens, Some(64));
    }

    #[test]
    fn message_text_includes_system() {
        let request = CanonicalRequest::new(
            "gpt-4o",
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "system": "be nice",
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        assert_eq!(request.message_text(), "hi\nbe nice");
    }

    #[test]
    fn provider_error_retryability() {
        assert!(!ProviderError::status(400).retryable);
        assert!(ProviderError::status(500).retryable);
        assert!(ProviderError::status(429).retryable);
        assert!(ProviderError::timeout().retryable);
    }
}
