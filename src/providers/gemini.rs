//! Google Gemini `generateContent` / `streamGenerateContent` adapter.
//!
//! Gemini uses `contents` + `parts` and the key in a header. Streaming forces
//! `alt=sse` so the shared SSE parser sees `data: {...}` frames.
use super::base::{
    normalise_usage, text_field, CanonicalRequest, ProviderAdapter, ProviderError,
    ProviderResponse, StreamOutcome,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// Percent-encode everything except RFC 3986 unreserved characters.
fn percent_encode_component(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn flatten_parts(parts: Option<&Value>) -> String {
    parts
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|part| part.get("text").and_then(|v| v.as_str()))
                .collect::<String>()
        })
        .unwrap_or_default()
}

fn flatten_blocks(content: &Value) -> String {
    match content {
        Value::Array(items) => items
            .iter()
            .filter_map(|block| block.get("text").and_then(|v| v.as_str()))
            .collect::<String>(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn map_finish(reason: Option<&str>) -> Option<String> {
    let reason = reason?;
    let mapped = match reason {
        "STOP" => "stop",
        "MAX_TOKENS" => "length",
        "SAFETY" => "content_filter",
        other => return Some(other.to_lowercase()),
    };
    Some(mapped.to_string())
}

pub struct GeminiAdapter {
    base_url: String,
}

impl GeminiAdapter {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
        }
    }
}

impl ProviderAdapter for GeminiAdapter {
    fn name(&self) -> &'static str {
        "gemini"
    }

    fn endpoint(&self, request: &CanonicalRequest) -> String {
        let (_, model) = CanonicalRequest::split_model(&request.model);
        let model = model.strip_prefix("models/").unwrap_or(model);
        // Percent-encode like `quote(model, safe="")`: keep RFC 3986 unreserved.
        let encoded = percent_encode_component(model);
        let action = if request.stream {
            "streamGenerateContent"
        } else {
            "generateContent"
        };
        if request.stream {
            format!("{}/v1beta/models/{encoded}:{action}?alt=sse", self.base_url)
        } else {
            format!("{}/v1beta/models/{encoded}:{action}", self.base_url)
        }
    }

    fn build_payload(&self, request: &CanonicalRequest) -> Value {
        let mut payload = request.payload.clone();
        let messages = match payload.remove("messages") {
            Some(Value::Array(items)) => items,
            _ => Vec::new(),
        };
        let mut system_parts: Vec<String> = Vec::new();
        let mut contents: Vec<Value> = Vec::new();
        for message in &messages {
            let Value::Object(map) = message else {
                continue;
            };
            let role = map.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content = map.get("content").cloned().unwrap_or_else(|| json!(""));
            let text = flatten_blocks(&content);
            if role == "system" {
                system_parts.push(text);
                continue;
            }
            contents.push(json!({
                "role": if role == "assistant" { "model" } else { "user" },
                "parts": [{"text": text}],
            }));
        }
        if let Some(Value::String(system)) = payload.get("system") {
            system_parts.push(system.clone());
        }

        let mut out = Map::new();
        out.insert("contents".into(), Value::Array(contents));
        if !system_parts.is_empty() {
            out.insert(
                "systemInstruction".into(),
                json!({"parts": [{"text": system_parts.join("\n\n")}]}),
            );
        }

        let mut generation = Map::new();
        if let Some(temperature) = payload
            .get("temperature")
            .cloned()
            .or_else(|| request.temperature.map(|t| json!(t)))
        {
            if !temperature.is_null() {
                generation.insert("temperature".into(), temperature);
            }
        }
        let max_tokens = payload
            .get("max_tokens")
            .and_then(|v| v.as_i64())
            .or(request.max_tokens);
        if let Some(max_tokens) = max_tokens.filter(|v| *v != 0) {
            generation.insert("maxOutputTokens".into(), json!(max_tokens));
        }
        if let Some(top_p) = payload.get("top_p") {
            if !top_p.is_null() {
                generation.insert("topP".into(), top_p.clone());
            }
        }
        if let Some(stop) = payload.get("stop") {
            let sequences = match stop {
                Value::Array(_) => stop.clone(),
                other => json!([other.clone()]),
            };
            generation.insert("stopSequences".into(), sequences);
        }
        if !generation.is_empty() {
            out.insert("generationConfig".into(), Value::Object(generation));
        }
        Value::Object(out)
    }

    fn headers(&self, credential: &str, _request: &CanonicalRequest) -> HashMap<String, String> {
        HashMap::from([
            ("x-goog-api-key".to_string(), credential.to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
        ])
    }

    fn parse_response(&self, body: &Value, model: &str) -> Result<ProviderResponse, ProviderError> {
        if let Some(error) = body.get("error") {
            let message = error
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("gemini error");
            return Err(ProviderError::new(message, None, true));
        }
        let usage = normalise_usage(body.get("usageMetadata"));
        let mut text = String::new();
        let mut finish: Option<String> = None;
        if let Some(Value::Object(candidate)) = body
            .get("candidates")
            .and_then(|v| v.as_array())
            .and_then(|items| items.first())
        {
            finish = map_finish(text_field(candidate, "finishReason"));
            text = flatten_parts(candidate.get("content").and_then(|c| c.get("parts")));
        }
        let body_model = body
            .get("modelVersion")
            .and_then(|v| v.as_str())
            .unwrap_or(model)
            .to_string();
        let normalised = json!({
            "id": body.get("responseId").cloned().unwrap_or(Value::Null),
            "object": "chat.completion",
            "model": body_model,
            "provider": self.name(),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens(),
            },
        });
        Ok(ProviderResponse {
            status_code: 200,
            body: normalised,
            usage,
            model: body_model,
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
                .unwrap_or("gemini stream error");
            return Err(ProviderError::new(message, None, true));
        }
        if let Some(usage) = data.get("usageMetadata") {
            outcome.usage = normalise_usage(Some(usage));
        }
        if let Some(model) = text_field(data, "modelVersion") {
            outcome.model = model.to_string();
        }
        let Some(Value::Object(candidate)) = data
            .get("candidates")
            .and_then(|v| v.as_array())
            .and_then(|items| items.first())
        else {
            return Ok(None);
        };
        if let Some(finish) = text_field(candidate, "finishReason") {
            outcome.finish_reason = map_finish(Some(finish));
        }
        let text = flatten_parts(candidate.get("content").and_then(|c| c.get("parts")));
        if !text.is_empty() {
            outcome.add_text(&text);
            return Ok(Some(text));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(payload: Value) -> CanonicalRequest {
        CanonicalRequest::new("gemini-2.0-flash", payload.as_object().unwrap().clone())
    }

    #[test]
    fn endpoint_encodes_model_and_stream_flag() {
        let adapter = GeminiAdapter::new("https://api.test/");
        assert_eq!(
            adapter.endpoint(&request(json!({"stream": false}))),
            "https://api.test/v1beta/models/gemini-2.0-flash:generateContent"
        );
        assert_eq!(
            adapter.endpoint(&request(json!({"stream": true}))),
            "https://api.test/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse"
        );
        let prefixed = CanonicalRequest::new("gemini/models/gemini-2.0-flash", Map::new());
        assert_eq!(
            adapter.endpoint(&prefixed),
            "https://api.test/v1beta/models/gemini-2.0-flash:generateContent"
        );
    }

    #[test]
    fn build_payload_maps_roles_and_config() {
        let adapter = GeminiAdapter::new("https://api.test");
        let payload = adapter.build_payload(&request(json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            "temperature": 0.3,
            "max_tokens": 32,
            "top_p": 0.9,
            "stop": "END",
        })));
        assert_eq!(payload["systemInstruction"]["parts"][0]["text"], "sys");
        let contents = payload["contents"].as_array().unwrap();
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(payload["generationConfig"]["temperature"], 0.3);
        assert_eq!(payload["generationConfig"]["maxOutputTokens"], 32);
        assert_eq!(payload["generationConfig"]["topP"], 0.9);
        assert_eq!(payload["generationConfig"]["stopSequences"][0], "END");
    }

    #[test]
    fn response_is_normalised() {
        let adapter = GeminiAdapter::new("https://api.test");
        let body = json!({
            "responseId": "r1",
            "modelVersion": "gemini-2.0-flash",
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "Hello"}, {"text": " there"}]},
            }],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2},
        });
        let response = adapter.parse_response(&body, "gemini-2.0-flash").unwrap();
        assert_eq!(
            response.body["choices"][0]["message"]["content"],
            "Hello there"
        );
        assert_eq!(response.body["choices"][0]["finish_reason"], "stop");
        // Gemini's camelCase `usageMetadata` counters are normalised.
        assert_eq!(response.usage.prompt_tokens, 1);
        assert_eq!(response.usage.completion_tokens, 2);
        assert_eq!(response.body["usage"]["total_tokens"], 3);
    }

    #[test]
    fn error_body_becomes_provider_error() {
        let adapter = GeminiAdapter::new("https://api.test");
        let body = json!({"error": {"message": "quota"}});
        assert_eq!(
            adapter.parse_response(&body, "m").unwrap_err().message,
            "quota"
        );
    }

    #[test]
    fn stream_collects_parts_and_finish() {
        let adapter = GeminiAdapter::new("https://api.test");
        let mut outcome = StreamOutcome::new("gemini-2.0-flash");
        let first = json!({"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]});
        let delta = adapter
            .parse_stream_event(None, first.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(delta.as_deref(), Some("Hel"));
        let last = json!({
            "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "lo"}]}}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4},
        });
        adapter
            .parse_stream_event(None, last.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(outcome.text(), "Hello");
        assert_eq!(outcome.finish_reason.as_deref(), Some("length"));
        assert_eq!(outcome.usage.prompt_tokens, 3);
        assert_eq!(outcome.usage.completion_tokens, 4);
    }
}
