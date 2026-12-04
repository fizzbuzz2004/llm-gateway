//! Payload-level governance: scan only user-controlled prompt surfaces.
use crate::pii::{PiiEngine, RedactionReport};
use serde_json::{Map, Value};

#[derive(Debug, Clone)]
pub struct GovernanceResult {
    pub payload: Map<String, Value>,
    pub report: RedactionReport,
    pub blocked: bool,
}

impl GovernanceResult {
    pub fn redactions(&self) -> i64 {
        self.report.total
    }
}

fn scrub_content(content: &Value, engine: &mut PiiEngine, report: &mut RedactionReport) -> Value {
    match content {
        Value::String(text) => {
            let (redacted, sub) = engine.redact_text(text);
            report.merge(&sub);
            Value::String(redacted)
        }
        Value::Array(blocks) => Value::Array(
            blocks
                .iter()
                .map(|block| match block {
                    Value::Object(map) => {
                        let mut new_block = map.clone();
                        for key in ["text", "content"] {
                            if let Some(Value::String(text)) = new_block.get(key) {
                                let (redacted, sub) = engine.redact_text(text);
                                report.merge(&sub);
                                new_block.insert(key.to_string(), Value::String(redacted));
                            }
                        }
                        Value::Object(new_block)
                    }
                    other => other.clone(),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Redact PII in an OpenAI-style chat completion payload.
pub fn scrub_chat_payload(
    payload: &Map<String, Value>,
    engine: &mut PiiEngine,
) -> GovernanceResult {
    let mut report = RedactionReport::default();
    if payload.is_empty() {
        return GovernanceResult {
            payload: payload.clone(),
            report,
            blocked: false,
        };
    }
    let mut scrubbed = payload.clone();

    if let Some(Value::Array(messages)) = scrubbed.get("messages").cloned() {
        let mut new_messages = Vec::with_capacity(messages.len());
        for message in &messages {
            let Value::Object(map) = message else {
                new_messages.push(message.clone());
                continue;
            };
            let mut map = map.clone();
            if map.contains_key("content") {
                let content = map.get("content").cloned().unwrap_or(Value::Null);
                let redacted = scrub_content(&content, engine, &mut report);
                map.insert("content".into(), redacted);
            }
            if let Some(Value::Array(calls)) = map.get("tool_calls").cloned() {
                let mut new_calls = Vec::with_capacity(calls.len());
                for call in &calls {
                    let mut call = call.clone();
                    if let Value::Object(call_map) = &mut call {
                        if let Some(Value::Object(function)) = call_map.get("function") {
                            let mut function = function.clone();
                            if let Some(Value::String(args)) = function.get("arguments") {
                                let (redacted, sub) = engine.redact_text(args);
                                report.merge(&sub);
                                function.insert("arguments".into(), Value::String(redacted));
                            }
                            call_map.insert("function".into(), Value::Object(function));
                        }
                    }
                    new_calls.push(call);
                }
                map.insert("tool_calls".into(), Value::Array(new_calls));
            }
            new_messages.push(Value::Object(map));
        }
        scrubbed.insert("messages".into(), Value::Array(new_messages));
    }

    for key in ["prompt", "input"] {
        if let Some(Value::String(text)) = scrubbed.get(key) {
            let (redacted, sub) = engine.redact_text(text);
            report.merge(&sub);
            scrubbed.insert(key.into(), Value::String(redacted));
        }
    }

    // Gemini nests prompts under contents[].parts[].text
    if let Some(Value::Array(contents)) = scrubbed.get("contents").cloned() {
        let mut new_contents = Vec::with_capacity(contents.len());
        for item in &contents {
            let mut item = item.clone();
            if let Value::Object(item_map) = &mut item {
                if let Some(parts) = item_map.get("parts") {
                    let mut new_parts = Vec::with_capacity(parts.as_array().map_or(0, Vec::len));
                    if let Value::Array(parts) = parts {
                        for part in parts {
                            let mut part = part.clone();
                            if let Value::Object(part_map) = &mut part {
                                if let Some(Value::String(text)) = part_map.get("text") {
                                    let (redacted, sub) = engine.redact_text(text);
                                    report.merge(&sub);
                                    part_map.insert("text".into(), Value::String(redacted));
                                }
                            }
                            new_parts.push(part);
                        }
                    }
                    item_map.insert("parts".into(), Value::Array(new_parts));
                }
            }
            new_contents.push(item);
        }
        scrubbed.insert("contents".into(), Value::Array(new_contents));
    }

    match scrubbed.get("system").cloned() {
        Some(Value::String(text)) => {
            let (redacted, sub) = engine.redact_text(&text);
            report.merge(&sub);
            scrubbed.insert("system".into(), Value::String(redacted));
        }
        Some(Value::Array(blocks)) => {
            let mut new_blocks = Vec::with_capacity(blocks.len());
            for block in &blocks {
                let mut block = block.clone();
                if let Value::Object(map) = &mut block {
                    if let Some(Value::String(text)) = map.get("text") {
                        let (redacted, sub) = engine.redact_text(text);
                        report.merge(&sub);
                        map.insert("text".into(), Value::String(redacted));
                    }
                }
                new_blocks.push(block);
            }
            scrubbed.insert("system".into(), Value::Array(new_blocks));
        }
        _ => {}
    }

    GovernanceResult {
        payload: scrubbed,
        report,
        blocked: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pii::build_engine;
    use serde_json::json;

    fn engine() -> PiiEngine {
        build_engine("placeholder", None, None, "llm-gateway-pii").unwrap()
    }

    fn as_map(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn chat_payload_roles_preserved() {
        let mut engine = engine();
        let payload = as_map(json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "My email is bob@example.org"},
            ],
        }));
        let result = scrub_chat_payload(&payload, &mut engine);
        let messages = result.payload["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[0]["content"], "You are helpful.");
        assert!(!messages[1]["content"]
            .as_str()
            .unwrap()
            .contains("bob@example.org"));
        assert_eq!(result.redactions(), 1);
    }

    #[test]
    fn multimodal_content_blocks_scrubbed() {
        let mut engine = engine();
        let payload = as_map(json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "call 030 12345678"},
                {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
            ]}]
        }));
        let result = scrub_chat_payload(&payload, &mut engine);
        let blocks = result.payload["messages"][0]["content"].as_array().unwrap();
        assert!(!blocks[0]["text"].as_str().unwrap().contains("030 12345678"));
        assert_eq!(blocks[1]["image_url"]["url"], "https://x/y.png");
    }

    #[test]
    fn anthropic_system_blocks_scrubbed() {
        let mut engine = engine();
        let payload = as_map(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "system": [{"type": "text", "text": "internal ref jane@corp.io"}],
        }));
        let result = scrub_chat_payload(&payload, &mut engine);
        assert!(!result.payload["system"][0]["text"]
            .as_str()
            .unwrap()
            .contains("jane@corp.io"));
    }

    #[test]
    fn structure_and_numeric_fields_untouched() {
        let mut engine = engine();
        let payload = as_map(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.2,
        }));
        let result = scrub_chat_payload(&payload, &mut engine);
        assert_eq!(result.payload["temperature"], 0.2);
        assert_eq!(result.payload["model"], "gpt-4o");
    }

    #[test]
    fn tool_call_arguments_scrubbed() {
        let mut engine = engine();
        let payload = as_map(json!({
            "messages": [{
                "role": "assistant",
                "tool_calls": [{"function": {"name": "lookup", "arguments": "{\"email\":\"a@b.com\"}"}}]
            }]
        }));
        let result = scrub_chat_payload(&payload, &mut engine);
        let args = result.payload["messages"][0]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap();
        assert!(!args.contains("a@b.com"));
    }

    #[test]
    fn gemini_parts_and_prompt_scrubbed() {
        let mut engine = engine();
        let payload = as_map(json!({
            "contents": [{"parts": [{"text": "mail x@y.com"}]}],
            "prompt": "ssn 123-45-6789",
        }));
        let result = scrub_chat_payload(&payload, &mut engine);
        assert!(!result.payload["contents"][0]["parts"][0]["text"]
            .as_str()
            .unwrap()
            .contains("x@y.com"));
        assert!(!result.payload["prompt"]
            .as_str()
            .unwrap()
            .contains("123-45-6789"));
    }
}
