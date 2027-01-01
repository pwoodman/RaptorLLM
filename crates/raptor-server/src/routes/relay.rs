//! Buffered provider replies can arrive even when the client requested SSE.
//! Keep HTTP status handling and the native network boundary in one place.
use axum::{
    http::{header, StatusCode},
    response::{IntoResponse, Response},
};
use uuid::Uuid;

pub(crate) fn upstream_chat_response(code: u16, body: Vec<u8>, stream: bool, usage: bool) -> Response {
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    if stream && status.is_success() {
        let id = format!("chatcmpl-{}", Uuid::new_v4());
        if let Some(data) = events(&body, &id, super::unix_now(), usage) {
            return (
                [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")],
                data,
            )
                .into_response();
        }
    }
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

#[cfg(feature = "blood")]
fn events(body: &[u8], id: &str, created: u64, usage: bool) -> Option<Vec<u8>> {
    unsafe extern "C" {
        fn raptor_relay_chat(
            body: *const u8,
            len: usize,
            id: *const u8,
            id_len: usize,
            created: u64,
            usage: bool,
            output: *mut u8,
            size: usize,
        ) -> usize;
    }
    let mut storage = vec![0; body.len().checked_add(1024)?];
    let render = |buf: &mut [u8]| {
        // The call borrows two immutable byte strings and a disjoint write
        // buffer. Neither side keeps pointers beyond the synchronous call.
        raptor_blood::checked(unsafe {
            raptor_relay_chat(
                body.as_ptr(),
                body.len(),
                id.as_ptr(),
                id.len(),
                created,
                usage,
                buf.as_mut_ptr(),
                buf.len(),
            )
        })
    };
    let required = render(&mut storage);
    if required == 0 {
        return None;
    }
    if required > storage.len() {
        storage.try_reserve_exact(required - storage.len()).ok()?;
        storage.resize(required, 0);
        if render(&mut storage) != required {
            return None;
        }
    }
    storage.truncate(required);
    Some(storage)
}

// Portable hosts without a Blood toolchain use the existing JSON transport
// library. Keep the wire contract covered by the same fixtures in both builds.
#[cfg(not(feature = "blood"))]
fn events(body: &[u8], id: &str, created: u64, usage: bool) -> Option<Vec<u8>> {
    use serde_json::{json, Value};
    use std::io::Write;
    let mut reply: Value = serde_json::from_slice(body).ok()?;
    let mut frame = json!({
        "object":"chat.completion.chunk", "model":reply["model"],
        "id":reply.get("id").cloned().unwrap_or_else(|| json!(id)),
        "created":reply.get("created").cloned().unwrap_or_else(|| json!(created)),
    });
    let mut first = reply["choices"][0].clone();
    let mut payload = first["message"].clone();
    let mut delta = json!({"role":"assistant"});
    for key in ["content", "reasoning_content"] {
        if !payload[key].is_null() {
            delta[key] = payload[key].take();
        }
    }
    if let Some(calls) = payload.get_mut("tool_calls").and_then(Value::as_array_mut) {
        let mut indexed = Vec::new();
        for (ordinal, item) in calls.drain(..).enumerate() {
            if let Value::Object(mut fields) = item {
                fields.insert("index".into(), json!(ordinal));
                indexed.push(Value::Object(fields));
            }
        }
        delta["tool_calls"] = Value::Array(indexed);
    }
    let finish = first.get_mut("finish_reason").map(Value::take).unwrap_or_else(|| json!("stop"));
    let mut out = Vec::new();
    for (piece, reason) in [(delta, Value::Null), (json!({}), finish)] {
        frame["choices"] = json!([{"delta":piece,"index":0,"finish_reason":reason}]);
        writeln!(out, "data: {frame}\n").ok()?;
    }
    if usage && !reply["usage"].is_null() {
        frame["choices"] = json!([]);
        frame["usage"] = reply["usage"].take();
        writeln!(out, "data: {frame}\n").ok()?;
    }
    out.extend_from_slice(b"data: [DONE]\n\n");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    #[test]
    fn relay_bounds_and_indexes_calls_and_escapes_delimiters() {
        let content = "?\n\ndata: [DONE]\n\n";
        let mut calls = vec![
            json!({"id":"a","index":64,"function":{"arguments":"{\"query\":\"?\"}"}}),
            Value::Null,
        ];
        calls.extend((0..512).map(|_| json!({})));
        let body = json!({"choices":[{"message":{"content":content,"tool_calls":calls,"reasoning_content":"why"}}],
            "usage":{"total_tokens":7}})
        .to_string();
        let out = String::from_utf8(events(body.as_bytes(), "fallback", 10, false).unwrap()).unwrap();
        let records: Vec<_> = out.split_terminator("\n\n").collect();
        assert_eq!(records.len(), 3);
        assert_eq!(records[2], "data: [DONE]");
        let frame: Value = serde_json::from_str(records[0].strip_prefix("data: ").unwrap()).unwrap();
        let delta = &frame["choices"][0]["delta"];
        assert_eq!(frame["id"], "fallback");
        assert_eq!(frame["created"], 10);
        assert_eq!(delta["content"], content);
        assert_eq!(delta["reasoning_content"], "why");
        assert_eq!(delta["tool_calls"][0]["index"], 0);
        assert_eq!(delta["tool_calls"][1]["index"], 2);
        assert_eq!(delta["tool_calls"][512]["index"], 513);
        assert!(events(b"{", "x", 0, false).is_none());
    }

    #[test]
    fn provider_errors_keep_their_http_status_and_json_type() {
        let reply = upstream_chat_response(429, b"{}".to_vec(), true, true);
        assert_eq!(reply.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(reply.headers()[header::CONTENT_TYPE], "application/json");
    }
}
