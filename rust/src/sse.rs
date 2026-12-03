//! Incremental Server-Sent Events decoding.
//!
//! Handles multi-line `data:` fields, comment lines, custom `event:` names and
//! chunks split arbitrarily across TCP packets. Nothing is emitted until a
//! blank-line terminator arrives, so partial JSON is never forwarded.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
}

impl SseEvent {
    pub fn is_done(&self) -> bool {
        self.data.trim() == "[DONE]"
    }
}

/// Incremental SSE frame decoder working on decoded text.
#[derive(Debug, Default)]
pub struct SseParser {
    buffer: String,
    event: Vec<String>,
    data: Vec<String>,
    id: Option<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a text chunk and return any complete events it completes.
    pub fn feed(&mut self, chunk: &str) -> Vec<SseEvent> {
        self.buffer.push_str(chunk);
        let mut events = Vec::new();
        while let Some(index) = self.buffer.find('\n') {
            let line: String = self.buffer.drain(..=index).collect();
            let line = line.trim_end_matches('\n').trim_end_matches('\r');
            if line.is_empty() {
                if let Some(event) = self.flush() {
                    events.push(event);
                }
                continue;
            }
            if line.starts_with(':') {
                continue; // comment / keep-alive
            }
            let (field, mut value) = match line.split_once(':') {
                Some((field, value)) => (field, value),
                None => (line, ""),
            };
            if let Some(stripped) = value.strip_prefix(' ') {
                value = stripped;
            }
            match field {
                "data" => self.data.push(value.to_string()),
                "event" => self.event.push(value.to_string()),
                "id" => self.id = Some(value.to_string()),
                _ => {}
            }
        }
        events
    }

    fn flush(&mut self) -> Option<SseEvent> {
        if self.data.is_empty() && self.event.is_empty() {
            return None;
        }
        let event = SseEvent {
            event: if self.event.is_empty() {
                None
            } else {
                Some(self.event.join("\n"))
            },
            data: self.data.join("\n"),
            id: self.id.clone(),
        };
        self.event.clear();
        self.data.clear();
        Some(event)
    }

    /// Emit a trailing event if the stream ended without a blank line.
    pub fn flush_trailing(&mut self) -> Option<SseEvent> {
        self.flush()
    }
}

/// Serialise one SSE frame when re-emitting normalised events.
pub fn format_sse(data: &str, event: Option<&str>, event_id: Option<&str>) -> String {
    let mut lines: Vec<String> = Vec::new();
    if let Some(event) = event {
        lines.push(format!("event: {event}"));
    }
    if let Some(event_id) = event_id {
        lines.push(format!("id: {event_id}"));
    }
    for line in data.split('\n') {
        lines.push(format!("data: {line}"));
    }
    format!("{}\n\n", lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_frames() {
        let mut parser = SseParser::new();
        let events = parser.feed("data: {\"a\":1}\n\ndata: [DONE]\n\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "{\"a\":1}");
        assert!(events[1].is_done());
    }

    #[test]
    fn handles_crlf_and_comments() {
        let mut parser = SseParser::new();
        let events = parser.feed(": keep-alive\r\nevent: delta\r\ndata: hello\r\n\r\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("delta"));
        assert_eq!(events[0].data, "hello");
    }

    #[test]
    fn buffers_until_blank_line() {
        let mut parser = SseParser::new();
        assert!(parser.feed("data: {\"partial\"").is_empty());
        assert!(parser.feed(":1}\n").is_empty());
        let events = parser.feed("\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "{\"partial\":1}");
    }

    #[test]
    fn joins_multiline_data() {
        let mut parser = SseParser::new();
        let events = parser.feed("data: line1\ndata: line2\n\n");
        assert_eq!(events[0].data, "line1\nline2");
    }

    #[test]
    fn flush_emits_trailing_event() {
        let mut parser = SseParser::new();
        // The streaming line is only parsed once its newline arrives.
        parser.feed("data: tail\n");
        let event = parser.flush_trailing().expect("trailing");
        assert_eq!(event.data, "tail");
    }

    #[test]
    fn format_round_trips() {
        let frame = format_sse("{\"x\":1}", Some("usage"), None);
        assert_eq!(frame, "event: usage\ndata: {\"x\":1}\n\n");
        let mut parser = SseParser::new();
        let events = parser.feed(&frame);
        assert_eq!(events[0].event.as_deref(), Some("usage"));
        assert_eq!(events[0].data, "{\"x\":1}");
    }

    #[test]
    fn empty_frame_is_not_emitted() {
        let mut parser = SseParser::new();
        assert!(parser.feed("\n\n").is_empty());
    }
}
