//! Anthropic Messages API adapter.
//!
//! Clients speak OpenAI chat-completions; this adapter translates both ways so a
//! single client SDK works across providers.
use super::base::{
    anthropic_message_to_openai, field, normalise_usage, openai_content_to_anthropic, text_field,
    CanonicalRequest, ProviderAdapter, ProviderError, ProviderResponse, StreamOutcome,
};
use crate::usage::Usage;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

const STOP_TO_ANTHROPIC: [(&str, &str); 3] = [
    ("stop", "end_turn"),
    ("length", "max_tokens"),
    ("tool_calls", "tool_use"),
];

fn reverse_stop(reason: Option<&str>) -> Option<String> {
    let reason = reason?;
    let mapped = match reason {
        "end_turn" => "stop",
        "max_tokens" => "length",
        "tool_use" => "tool_calls",
        other => other,
    };
    Some(mapped.to_string())
}

fn flatten_content(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

pub struct AnthropicAdapter {
    base_url: String,
    version: String,
}

impl AnthropicAdapter {
    pub fn new(base_url: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            version: version.into(),
        }
    }
}

impl ProviderAdapter for AnthropicAdapter {
    fn name(&self) -> &'static str {
        "anthropic"
    }

    fn endpoint(&self, _request: &CanonicalRequest) -> String {
        format!("{}/v1/messages", self.base_url)
    }

    fn build_payload(&self, request: &CanonicalRequest) -> Value {
        let (_, model) = CanonicalRequest::split_model(&request.model);
        let mut payload = request.payload.clone();
        let messages = match payload.remove("messages") {
            Some(Value::Array(items)) => items,
            _ => Vec::new(),
        };

        let mut system_parts: Vec<String> = Vec::new();
        let mut converted: Vec<Value> = Vec::new();
        for message in &messages {
            let Value::Object(map) = message else {
                continue;
            };
            let role = map.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content = map.get("content").cloned().unwrap_or_else(|| json!(""));
            if role == "system" {
                if let Value::String(text) = &content {
                    system_parts.push(text.clone());
                }
                continue;
            }
            if role == "tool" {
                // Anthropic requires tool results inside a user turn; a run of
                // consecutive tool results is merged into one user message.
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": map.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or(""),
                    "content": flatten_content(&content),
                });
                if let Some(Value::Object(last)) = converted.last_mut() {
                    if last.get("role").and_then(|v| v.as_str()) == Some("user")
                        && last
                            .get("content")
                            .and_then(|v| v.as_array())
                            .is_some_and(|blocks| {
                                blocks.iter().all(|block| {
                                    block.get("type").and_then(|v| v.as_str())
                                        == Some("tool_result")
                                })
                            })
                    {
                        if let Some(Value::Array(blocks)) = last.get_mut("content") {
                            blocks.push(block);
                            continue;
                        }
                    }
                }
                converted.push(json!({"role": "user", "content": [block]}));
                continue;
            }
            // A plain user string needs no conversion (and keeps the wire
            // shape simple); parts, images and tool_calls become blocks.
            if content.is_string() && !map.contains_key("tool_calls") {
                converted.push(json!({
                    "role": if role == "assistant" { "assistant" } else { "user" },
                    "content": content,
                }));
                continue;
            }
            let blocks = openai_content_to_anthropic(&content, map.get("tool_calls"));
            converted.push(json!({
                "role": if role == "assistant" { "assistant" } else { "user" },
                "content": blocks,
            }));
        }

        let max_tokens = payload
            .get("max_tokens")
            .and_then(|v| v.as_i64())
            .filter(|v| *v != 0)
            .or(request.max_tokens)
            .unwrap_or(1024);
        let mut out = Map::new();
        out.insert("model".into(), Value::String(model.to_string()));
        out.insert("messages".into(), Value::Array(converted));
        out.insert("max_tokens".into(), json!(max_tokens));
        if !system_parts.is_empty() {
            out.insert("system".into(), Value::String(system_parts.join("\n\n")));
        }
        if let Some(system) = payload.get("system") {
            if !out.contains_key("system") {
                out.insert("system".into(), system.clone());
            }
        }
        let temperature = payload
            .get("temperature")
            .cloned()
            .or_else(|| request.temperature.map(|t| json!(t)));
        if let Some(temperature) = temperature {
            if !temperature.is_null() {
                out.insert("temperature".into(), temperature);
            }
        }
        if let Some(stop) = payload.get("stop") {
            let mapped: Vec<Value> = match stop {
                Value::Array(items) => items
                    .iter()
                    .map(|item| {
                        let text = item.as_str().unwrap_or("");
                        Value::String(
                            STOP_TO_ANTHROPIC
                                .iter()
                                .find(|(from, _)| *from == text)
                                .map(|(_, to)| to.to_string())
                                .unwrap_or_else(|| text.to_string()),
                        )
                    })
                    .collect(),
                Value::String(text) => {
                    let mapped = STOP_TO_ANTHROPIC
                        .iter()
                        .find(|(from, _)| from == text)
                        .map(|(_, to)| to.to_string())
                        .unwrap_or_else(|| text.clone());
                    vec![Value::String(mapped)]
                }
                _ => Vec::new(),
            };
            if !mapped.is_empty() {
                out.insert("stop_sequences".into(), Value::Array(mapped));
            }
        }
        if let Some(top_p) = payload.get("top_p") {
            if !top_p.is_null() {
                out.insert("top_p".into(), top_p.clone());
            }
        }
        if let Some(Value::Array(tools)) = payload.get("tools").filter(|v| v.is_array()) {
            let converted_tools: Vec<Value> = tools
                .iter()
                .filter_map(|tool| {
                    let function = tool.get("function").or(Some(tool))?;
                    let name = function.get("name").and_then(|v| v.as_str())?;
                    Some(json!({
                        "name": name,
                        "description": function.get("description").cloned().unwrap_or(Value::Null),
                        "input_schema": function
                            .get("parameters")
                            .cloned()
                            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    }))
                })
                .collect();
            if !converted_tools.is_empty() {
                out.insert("tools".into(), Value::Array(converted_tools));
                if let Some(choice) = payload.get("tool_choice") {
                    let mapped = match choice {
                        Value::String(text) if text == "auto" => json!({"type": "auto"}),
                        Value::String(text) if text == "required" => json!({"type": "any"}),
                        Value::String(text) if text == "none" => json!({"type": "auto"}),
                        Value::Object(map) => map
                            .get("function")
                            .and_then(|function| function.get("name"))
                            .map(|name| json!({"type": "tool", "name": name}))
                            .unwrap_or_else(|| json!({"type": "auto"})),
                        _ => json!({"type": "auto"}),
                    };
                    out.insert("tool_choice".into(), mapped);
                }
            }
        }
        if request.stream {
            out.insert("stream".into(), Value::Bool(true));
        }
        Value::Object(out)
    }

    fn headers(&self, credential: &str, _request: &CanonicalRequest) -> HashMap<String, String> {
        HashMap::from([
            ("x-api-key".to_string(), credential.to_string()),
            ("anthropic-version".to_string(), self.version.clone()),
            ("Content-Type".to_string(), "application/json".to_string()),
        ])
    }

    fn parse_response(&self, body: &Value, model: &str) -> Result<ProviderResponse, ProviderError> {
        let usage = normalise_usage(body.get("usage"));
        let content: String = body
            .get("content")
            .and_then(|v| v.as_array())
            .map(|blocks| {
                blocks
                    .iter()
                    .filter_map(|block| {
                        let Value::Object(map) = block else {
                            return None;
                        };
                        if map.get("type").and_then(|v| v.as_str()) == Some("text") {
                            map.get("text").and_then(|v| v.as_str())
                        } else {
                            None
                        }
                    })
                    .collect::<String>()
            })
            .unwrap_or_default();
        let body_model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(model)
            .to_string();
        let (tool_text, tool_calls) = body
            .get("content")
            .map(anthropic_message_to_openai)
            .unwrap_or_default();
        let mut message = json!({"role": "assistant", "content": content});
        if !tool_text.is_empty() {
            message["content"] = Value::String(tool_text);
        }
        if !tool_calls.is_empty() {
            message["tool_calls"] = Value::Array(tool_calls);
        }
        let normalised = json!({
            "id": body.get("id").cloned().unwrap_or(Value::Null),
            "object": "chat.completion",
            "created": body.get("created").cloned().unwrap_or(Value::Null),
            "model": body_model,
            "provider": self.name(),
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": reverse_stop(body.get("stop_reason").and_then(|v| v.as_str())),
            }],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens(),
            },
            "raw_stop_reason": body.get("stop_reason").cloned().unwrap_or(Value::Null),
        });
        Ok(ProviderResponse {
            status_code: 200,
            body: normalised.clone(),
            usage,
            model: body_model,
            provider: self.name().to_string(),
            headers: HashMap::new(),
        })
    }

    fn parse_stream_event(
        &self,
        event_name: Option<&str>,
        data: &Map<String, Value>,
        outcome: &mut StreamOutcome,
    ) -> Result<Option<String>, ProviderError> {
        let kind = text_field(data, "type").or(event_name).unwrap_or("");
        match kind {
            "error" => {
                let message = field(data, "error")
                    .and_then(|e| text_field(e, "message"))
                    .unwrap_or("upstream stream error");
                Err(ProviderError::new(message, None, true))
            }
            "message_start" => {
                if let Some(message) = field(data, "message") {
                    if let Some(model) = text_field(message, "model") {
                        outcome.model = model.to_string();
                    }
                    let usage = field(message, "usage");
                    outcome.usage = Usage {
                        prompt_tokens: usage
                            .and_then(|u| u.get("input_tokens"))
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0),
                        completion_tokens: 0,
                        cached_tokens: usage
                            .and_then(|u| u.get("cache_read_input_tokens"))
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0),
                    };
                }
                Ok(None)
            }
            "content_block_start" => {
                // A tool_use block carries its id and name; the arguments arrive
                // as input_json_delta fragments and are joined by the caller.
                if let Some(block) = field(data, "content_block") {
                    if text_field(block, "type") == Some("tool_use") {
                        outcome.tool_name = Some(
                            block
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                        );
                        outcome.tool_id =
                            block.get("id").and_then(|v| v.as_str()).map(str::to_string);
                        outcome.tool_input.clear();
                    }
                }
                Ok(None)
            }
            "content_block_delta" => {
                let delta = field(data, "delta");
                match delta.and_then(|delta| text_field(delta, "type")) {
                    Some("text_delta") => {
                        let text = delta
                            .and_then(|delta| text_field(delta, "text"))
                            .map(str::to_string);
                        if let Some(text) = &text {
                            outcome.add_text(text);
                        }
                        Ok(text)
                    }
                    Some("input_json_delta") => {
                        if let Some(fragment) =
                            delta.and_then(|delta| text_field(delta, "partial_json"))
                        {
                            outcome.tool_input.push_str(fragment);
                        }
                        Ok(None)
                    }
                    _ => Ok(None),
                }
            }
            "message_delta" => {
                if let Some(delta) = field(data, "delta") {
                    if let Some(stop) = text_field(delta, "stop_reason") {
                        outcome.finish_reason = reverse_stop(Some(stop));
                    }
                }
                if let Some(usage) = field(data, "usage") {
                    let output = usage
                        .get("output_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    outcome.usage.completion_tokens = output;
                }
                Ok(None)
            }
            "message_stop" => {
                if outcome.finish_reason.is_none() {
                    outcome.finish_reason = Some("stop".into());
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(payload: Value) -> CanonicalRequest {
        CanonicalRequest::new("claude-3-5-sonnet", payload.as_object().unwrap().clone())
    }

    #[test]
    fn translates_messages_and_system() {
        let adapter = AnthropicAdapter::new("https://api.test/", "2023-06-01");
        let payload = adapter.build_payload(&request(json!({
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "tool", "content": "result", "tool_call_id": "call_1"},
            ],
            "temperature": 0.4,
            "stop": ["length"],
        })));
        assert_eq!(payload["model"], "claude-3-5-sonnet");
        assert_eq!(payload["system"], "be terse");
        assert_eq!(payload["max_tokens"], 1024);
        let messages = payload["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[2]["content"][0]["type"], "tool_result");
        assert_eq!(messages[2]["content"][0]["tool_use_id"], "call_1");
        assert_eq!(payload["stop_sequences"][0], "max_tokens");
        assert_eq!(payload["temperature"], 0.4);
        assert_eq!(adapter.headers("k", &request(json!({})))["x-api-key"], "k");
        assert_eq!(
            adapter.headers("k", &request(json!({})))["anthropic-version"],
            "2023-06-01"
        );
    }

    #[test]
    fn response_is_normalised_to_openai_shape() {
        let adapter = AnthropicAdapter::new("https://api.test", "2023-06-01");
        let body = json!({
            "id": "msg_1", "model": "claude-3-5-sonnet-20241022",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Hello "}, {"type": "tool_use"}],
            "usage": {"input_tokens": 9, "output_tokens": 3},
        });
        let response = adapter.parse_response(&body, "claude-3-5-sonnet").unwrap();
        assert_eq!(response.body["object"], "chat.completion");
        assert_eq!(response.body["choices"][0]["finish_reason"], "stop");
        assert_eq!(response.body["choices"][0]["message"]["content"], "Hello ");
        assert_eq!(response.body["usage"]["total_tokens"], 12);
        assert_eq!(response.usage.prompt_tokens, 9);
        assert_eq!(response.provider, "anthropic");
    }

    #[test]
    fn stream_lifecycle() {
        let adapter = AnthropicAdapter::new("https://api.test", "2023-06-01");
        let mut outcome = StreamOutcome::new("claude-3-5-sonnet");
        let start = json!({"type": "message_start", "message": {
            "model": "claude-3-5-sonnet-20241022",
            "usage": {"input_tokens": 11, "cache_read_input_tokens": 4},
        }});
        adapter
            .parse_stream_event(None, start.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(outcome.model, "claude-3-5-sonnet-20241022");
        assert_eq!(outcome.usage.prompt_tokens, 11);
        assert_eq!(outcome.usage.cached_tokens, 4);

        let delta =
            json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}});
        let text = adapter
            .parse_stream_event(None, delta.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(text.as_deref(), Some("Hi"));

        let stop = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}});
        adapter
            .parse_stream_event(None, stop.as_object().unwrap(), &mut outcome)
            .unwrap();
        assert_eq!(outcome.finish_reason.as_deref(), Some("stop"));
        assert_eq!(outcome.usage.completion_tokens, 2);
        assert_eq!(outcome.text(), "Hi");
    }
}
