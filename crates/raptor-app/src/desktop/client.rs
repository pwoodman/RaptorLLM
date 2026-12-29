//! Drive the same Rust handlers as the API without a socket or a browser.
use anyhow::{bail, Result};
use axum::{
    body::{to_bytes, Body},
    http::Request,
    Router,
};
use futures::StreamExt;
use serde_json::{json, Value};
use tower::ServiceExt;

pub fn escape(s: &str) -> String {
    url::form_urlencoded::byte_serialize(s.as_bytes())
        .collect::<String>()
        .replace('+', "%20")
}

#[derive(Clone)]
pub struct Client(pub Router);

impl Client {
    #[cfg(test)]
    pub async fn dispatch(&self, method: &str, path: &str, body: Value, revision: Option<&str>, emit: impl FnMut(Value)) -> Result<Value> {
        self.dispatch_with_control(method, path, body, revision, None, emit).await
    }

    // Save large file parts once in the content-addressed store. Resolve only
    // the current request, so opening history cannot read every saved file.
    pub async fn dispatch_with_control(
        &self,
        method: &str,
        path: &str,
        mut body: Value,
        revision: Option<&str>,
        control: Option<raptor_engine::RequestControl>,
        emit: impl FnMut(Value),
    ) -> Result<Value> {
        let save = method == "PUT" && path.starts_with("raptor/chats/");
        if save || path == "chat/completions" {
            if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
                for message in messages {
                    let Some(parts) = message["content"].as_array_mut() else { continue };
                    for part in parts {
                        if save && matches!(part["type"].as_str(), Some("image_url" | "file" | "input_audio")) {
                            let stored = self.call("PUT", "raptor/attachments", part.take(), None, None, |_| {}).await?;
                            *part = json!({"type":"raptor_attachment","id":stored["id"]});
                        } else if !save && part["type"] == "raptor_attachment" {
                            let id = part["id"]
                                .as_str()
                                .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                                .ok_or_else(|| anyhow::anyhow!("Invalid attachment reference"))?;
                            *part = self
                                .call("GET", &format!("raptor/attachments/{id}"), Value::Null, None, None, |_| {})
                                .await?;
                        }
                    }
                }
            }
        }
        self.call(method, path, body, revision, control, emit).await
    }

    async fn call(
        &self,
        method: &str,
        path: &str,
        body: Value,
        revision: Option<&str>,
        control: Option<raptor_engine::RequestControl>,
        mut stream: impl FnMut(Value),
    ) -> Result<Value> {
        let mut req = Request::builder()
            .method(method)
            .uri(format!("/v1/{path}"))
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("x-raptor-source", "chat");
        if let Some(revision) = revision {
            req = req.header("if-match", format!("\"{revision}\""));
        }
        if let Some(control) = control {
            req = req.extension(control);
        }
        let data = if body.is_null() {
            Body::empty()
        } else {
            Body::from(serde_json::to_vec(&body)?)
        };
        let response = self.0.clone().oneshot(req.body(data)?).await?;
        let code = response.status();
        if code.is_success() && path == "chat/completions" {
            let trace_id = response
                .headers()
                .get("x-raptor-trace-id")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let mut pending = Vec::new();
            let mut frames = response.into_body().into_data_stream();
            while let Some(bytes) = frames.next().await {
                if decode(&mut pending, &bytes?, &mut stream)? {
                    return Ok(json!({"trace_id":trace_id}));
                }
            }
            bail!("Generation stopped before the reply was complete");
        }
        let bytes = to_bytes(response.into_body(), 64 * 1024 * 1024)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let result = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!(String::from_utf8_lossy(&bytes)));
        if !code.is_success() {
            let message = result["error"]["message"]
                .as_str()
                .or_else(|| result["error"].as_str())
                .or_else(|| result.as_str())
                .unwrap_or("Request failed");
            bail!("{code} · {message}");
        }
        Ok(result)
    }
}

// UTF-8 code points and SSE lines can both straddle body frames.
fn decode(pending: &mut Vec<u8>, bytes: &[u8], mut emit: impl FnMut(Value)) -> Result<bool> {
    pending.extend_from_slice(bytes);
    while let Some(end) = pending.iter().position(|&b| b == b'\n') {
        let line = pending.drain(..=end).collect::<Vec<_>>();
        let Some(data) = std::str::from_utf8(&line)?.strip_prefix("data:") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            return Ok(true);
        }
        let chunk: Value = serde_json::from_str(data)?;
        if !chunk["error"].is_null() {
            bail!("{}", chunk["error"]);
        }
        emit(chunk);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn chat_returns_server_trace_header_only() {
        use axum::routing::post;
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    [("x-raptor-trace-id", "trace-123")],
                    "data: {\"id\":\"chatcmpl-other\"}\n\ndata: [DONE]\n\n",
                )
            }),
        );
        let result = Client(app)
            .dispatch("POST", "chat/completions", json!({}), None, |_| {})
            .await
            .unwrap();
        assert_eq!(result["trace_id"], "trace-123");
    }

    #[tokio::test]
    async fn save_and_reopen_an_attachment_in_memory() {
        use axum::{
            routing::{get, post, put},
            Json,
        };
        let app = Router::new()
            .route(
                "/v1/raptor/attachments",
                put(|Json(data): Json<Value>| async move {
                    assert_eq!(data["type"], "file");
                    Json(json!({"id":"a".repeat(64)}))
                }),
            )
            .route(
                "/v1/raptor/attachments/{id}",
                get(|| async { Json(json!({"type":"file","file":{"filename":"hello.txt"}})) }),
            )
            .route("/v1/raptor/chats/abc", put(|body: Json<Value>| async move { body }))
            .route(
                "/v1/chat/completions",
                post(|Json(data): Json<Value>| async move {
                    assert_eq!(data["messages"][0]["content"][1]["file"]["filename"], "hello.txt");
                    "data: [DONE]\n\n"
                }),
            );
        let client = Client(app);
        let data =
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"read"},{"type":"file","file":{"filename":"hello.txt"}}]}]});
        let record = client.dispatch("PUT", "raptor/chats/abc", data, None, |_| {}).await.unwrap();
        assert_eq!(record["messages"][0]["content"][1]["type"], "raptor_attachment");
        client.dispatch("POST", "chat/completions", record, None, |_| {}).await.unwrap();
    }

    #[tokio::test]
    async fn chat_dispatch_passes_its_control_without_affecting_another_request() {
        use axum::{routing::post, Extension};
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|Extension(control): Extension<raptor_engine::RequestControl>| async move {
                assert!(matches!(control.check(), Err(raptor_engine::EngineError::Cancelled)));
                "data: {\"error\":{\"type\":\"cancelled\"}}\n\n"
            }),
        );
        let control = raptor_engine::RequestControl::default();
        let unrelated = raptor_engine::RequestControl::default();
        control.cancel();
        let result = Client(app)
            .dispatch_with_control("POST", "chat/completions", json!({}), None, Some(control), |_| {})
            .await;
        assert!(result.is_err());
        assert!(unrelated.check().is_ok());
    }

    #[test]
    fn fragmented_events() {
        let mut pending = vec![];
        let mut values = vec![];
        let data = ": ping\n\ndata: {\"answer\":\"世界\"}\r\n\ndata: [DONE]\n";
        for (i, b) in data.bytes().enumerate() {
            assert_eq!(decode(&mut pending, &[b], |v| values.push(v)).unwrap(), i + 1 == data.len());
        }
        assert_eq!(values, vec![json!({"answer":"世界"})]);
        assert!(decode(&mut pending, b"data: {\"error\":\"no\"}\n", |_| {}).is_err());
        assert_eq!(escape("a/b +#"), "a%2Fb%20%2B%23");
    }

    #[test]
    fn streamed_partial_is_emitted_before_a_typed_cancellation() {
        let mut pending = Vec::new();
        let mut values = Vec::new();
        let partial = b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
        assert!(!decode(&mut pending, partial, |v| values.push(v)).unwrap());
        assert!(decode(
            &mut pending,
            b"data: {\"error\":{\"type\":\"cancelled\",\"message\":\"request cancelled\"}}\n\n",
            |_| {}
        )
        .is_err());
        assert_eq!(values[0]["choices"][0]["delta"]["content"], "partial");
    }
}
