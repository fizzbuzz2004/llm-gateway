//! Provider adapter fidelity through the real proxy: multi-turn tools,
//! parallel tool calls, multimodal parts and streamed tool calls.
mod common;

use common::{auth_headers, chat_with, forwarded_messages, MockUpstream, TestApp, ACME, GLOBEX};
use serde_json::{json, Map, Value};

fn body_with(messages: Value) -> Map<String, Value> {
    json!({ "messages": messages }).as_object().unwrap().clone()
}

async fn post(app: &TestApp, model: &str, payload: &Map<String, Value>, key: &str) -> common::Resp {
    let mut body = payload.clone();
    body.insert("model".into(), json!(model));
    app.client
        .post_json("/v1/chat/completions", &json!(body), auth_headers(key))
        .await
}

// --------------------------------------------------------------------------- //
// Tool calling: OpenAI passes through, Anthropic and Gemini translate
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn openai_forwards_tools_and_tool_results_untouched() {
    let app = TestApp::start().await;
    let payload = body_with(json!([
        { "role": "user", "content": "weather in Berlin?" },
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Berlin\"}"}
            }]
        },
        { "role": "tool", "tool_call_id": "call_1", "content": "18C, sunny" }
    ]));

    let response = post(&app, "openai/gpt-4o", &payload, ACME).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());

    let forwarded = app.upstream.first();
    let messages = forwarded_messages(&forwarded);
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["tool_calls"][0]["id"], "call_1");
    assert_eq!(messages[2]["tool_call_id"], "call_1");
}

#[tokio::test]
async fn anthropic_translates_single_and_parallel_tool_calls_with_results() {
    let app = TestApp::start().await;
    let payload = body_with(json!([
        { "role": "system", "content": "You are terse." },
        { "role": "user", "content": "Weather in Berlin and Paris?" },
        {
            "role": "assistant",
            "content": "Checking both.",
            "tool_calls": [
                {
                    "id": "call_be",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Berlin\"}"}
                },
                {
                    "id": "call_pa",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }
            ]
        },
        { "role": "tool", "tool_call_id": "call_be", "content": "18C" },
        { "role": "tool", "tool_call_id": "call_pa", "content": "21C" }
    ]));

    let response = post(&app, "anthropic/claude-3-5-sonnet", &payload, GLOBEX).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());

    let forwarded = app.upstream.first();
    assert!(forwarded.path.starts_with("/v1/messages"));
    let messages = forwarded_messages(&forwarded);
    assert_eq!(messages[0]["role"], "user");

    // Assistant turn: text plus two parallel tool_use blocks.
    let assistant = &messages[1];
    assert_eq!(assistant["role"], "assistant");
    let blocks = assistant["content"].as_array().expect("block array");
    assert_eq!(blocks[0], json!({"type": "text", "text": "Checking both."}));
    assert_eq!(blocks[1]["type"], "tool_use");
    assert_eq!(blocks[1]["id"], "call_be");
    assert_eq!(blocks[1]["input"]["city"], "Berlin");
    assert_eq!(blocks[2]["type"], "tool_use");
    assert_eq!(blocks[2]["id"], "call_pa");

    // Two consecutive tool results merge into one user turn.
    assert_eq!(messages.len(), 3, "tool results should merge: {messages:?}");
    let results = messages[2]["content"].as_array().expect("results");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["type"], "tool_result");
    assert_eq!(results[0]["tool_use_id"], "call_be");
    assert_eq!(results[1]["tool_use_id"], "call_pa");
    // System message became Anthropic's top-level `system`.
    assert_eq!(forwarded.body["system"], "You are terse.");
}

#[tokio::test]
async fn anthropic_translates_tool_definitions_and_choice() {
    let app = TestApp::start().await;
    let mut payload = body_with(json!([{"role": "user", "content": "hi"}]));
    payload.insert(
        "tools".into(),
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }]),
    );
    payload.insert("tool_choice".into(), json!("required"));

    let response = post(&app, "anthropic/claude-3-5-sonnet", &payload, GLOBEX).await;
    assert_eq!(response.status(), 200);
    let forwarded = app.upstream.first();
    assert_eq!(forwarded.body["tools"][0]["name"], "get_weather");
    assert_eq!(
        forwarded.body["tools"][0]["input_schema"]["properties"]["city"]["type"],
        "string"
    );
    assert_eq!(forwarded.body["tool_choice"]["type"], "any");
}

#[tokio::test]
async fn gemini_translates_tools_calls_and_function_responses() {
    let app = TestApp::start().await;
    let mut payload = body_with(json!([
        { "role": "user", "content": "Weather in Berlin and Paris?" },
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Berlin\"}"}},
                {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
            ]
        },
        { "role": "tool", "tool_call_id": "a", "content": "{\"temp_c\":18}" }
    ]));
    payload.insert(
        "tools".into(),
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }]),
    );

    let response = post(&app, "gemini/gemini-2.0-flash", &payload, ACME).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());
    let forwarded = app.upstream.first();
    assert!(forwarded.path.starts_with("/v1beta/models/"));

    let contents = forwarded.body["contents"].as_array().expect("contents");
    assert_eq!(contents[0]["role"], "user");
    // Assistant turn becomes a model turn with two functionCall parts.
    assert_eq!(contents[1]["role"], "model");
    let parts = contents[1]["parts"].as_array().expect("parts");
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["functionCall"]["name"], "get_weather");
    assert_eq!(parts[0]["functionCall"]["args"]["city"], "Berlin");
    assert_eq!(parts[1]["functionCall"]["args"]["city"], "Paris");

    // The tool result becomes a user functionResponse with parsed args.
    assert_eq!(contents[2]["role"], "user");
    assert_eq!(
        contents[2]["parts"][0]["functionResponse"]["response"]["temp_c"],
        18
    );
    assert_eq!(
        forwarded.body["tools"][0]["functionDeclarations"][0]["name"],
        "get_weather"
    );
}

// --------------------------------------------------------------------------- //
// Multimodal content
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn anthropic_translates_image_url_and_base64_parts() {
    let app = TestApp::start().await;
    let payload = body_with(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe these"},
            {"type": "image_url", "image_url": {"url": "https://cdn.test/cat.png"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAABBBB"}}
        ]
    }]));

    let response = post(&app, "anthropic/claude-3-5-sonnet", &payload, GLOBEX).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());
    let blocks = forwarded_messages(&app.upstream.first())[0]["content"]
        .as_array()
        .expect("blocks")
        .clone();
    assert_eq!(blocks[0], json!({"type": "text", "text": "Describe these"}));
    assert_eq!(blocks[1]["type"], "image");
    assert_eq!(
        blocks[1]["source"],
        json!({"type": "url", "url": "https://cdn.test/cat.png"})
    );
    assert_eq!(blocks[2]["source"]["type"], "base64");
    assert_eq!(blocks[2]["source"]["media_type"], "image/png");
    assert_eq!(blocks[2]["source"]["data"], "AAAABBBB");
}

#[tokio::test]
async fn gemini_translates_image_parts_to_inline_and_file_data() {
    let app = TestApp::start().await;
    let payload = body_with(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZZZZ"}},
            {"type": "image_url", "image_url": {"url": "https://cdn.test/dog.jpg"}}
        ]
    }]));

    let response = post(&app, "gemini/gemini-2.0-flash", &payload, ACME).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());
    let parts = app.upstream.first().body["contents"][0]["parts"]
        .as_array()
        .expect("parts")
        .clone();
    assert_eq!(parts[0]["text"], "What is this?");
    assert_eq!(parts[1]["inlineData"]["mimeType"], "image/jpeg");
    assert_eq!(parts[1]["inlineData"]["data"], "ZZZZ");
    assert_eq!(parts[2]["fileData"]["fileUri"], "https://cdn.test/dog.jpg");
}

#[tokio::test]
async fn openai_preserves_multimodal_parts() {
    let app = TestApp::start().await;
    let payload = body_with(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQQQ", "detail": "high"}}
        ]
    }]));
    let response = post(&app, "openai/gpt-4o", &payload, ACME).await;
    assert_eq!(response.status(), 200);
    let parts = forwarded_messages(&app.upstream.first())[0]["content"]
        .as_array()
        .expect("parts")
        .clone();
    assert_eq!(parts[1]["image_url"]["detail"], "high");
}

// --------------------------------------------------------------------------- //
// Streamed tool calls
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn anthropic_streamed_tool_use_becomes_openai_tool_calls() {
    let app = TestApp::start().await;
    app.upstream.set_stream_body(
        "event: message_start\n\
         data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-3-5-sonnet\",\"usage\":{\"input_tokens\":9}}}\n\n\
         event: content_block_start\n\
         data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\"}}\n\n\
         event: content_block_delta\n\
         data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\"}}\n\n\
         event: content_block_delta\n\
         data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Berlin\\\"}\"}}\n\n\
         event: message_delta\n\
         data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n\
         event: message_stop\n\
         data: {\"type\":\"message_stop\"}\n\n",
    );

    let payload = chat_with(json!({
        "stream": true,
        "messages": [{"role": "user", "content": "weather?"}]
    }));
    let response = post(&app, "anthropic/claude-3-5-sonnet", &payload, GLOBEX).await;
    assert_eq!(response.status(), 200);
    let frames: Vec<Value> = response
        .sse_lines()
        .iter()
        .filter_map(|line| line.strip_prefix("data: {"))
        .map(|body| serde_json::from_str(&format!("{{{body}")).expect("frame json"))
        .collect();

    let call = frames
        .iter()
        .find_map(|frame| frame["choices"][0]["delta"]["tool_calls"].as_array())
        .and_then(|calls| calls.first().cloned())
        .expect("tool_calls delta");
    assert_eq!(call["id"], "toolu_1");
    assert_eq!(call["function"]["name"], "get_weather");
    let arguments: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments["city"], "Berlin");

    let terminal = frames
        .iter()
        .find(|frame| frame["choices"][0]["finish_reason"].is_string())
        .expect("terminal frame");
    assert_eq!(terminal["choices"][0]["finish_reason"], "tool_calls");
    // Usage from message_start/message_delta is preserved.
    assert_eq!(terminal["usage"]["prompt_tokens"], 9);
    assert_eq!(terminal["usage"]["completion_tokens"], 5);
}

#[tokio::test]
async fn gemini_nonstream_function_call_is_normalised() {
    let upstream = MockUpstream::start().await;
    // The shared mock returns plain text, so assert the adapter shape directly
    // against a canned Gemini body.
    let adapter = llm_gateway::providers::gemini::GeminiAdapter::new(&upstream.base_url);
    let parsed = llm_gateway::providers::base::ProviderAdapter::parse_response(
        &adapter,
        &json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Berlin"}}}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2}
        }),
        "gemini-2.0-flash",
    )
    .unwrap();
    let message = &parsed.body["choices"][0]["message"];
    assert_eq!(parsed.body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
    let arguments: Value = serde_json::from_str(
        message["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(arguments["city"], "Berlin");
}
